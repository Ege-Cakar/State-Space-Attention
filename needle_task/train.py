from __future__ import annotations

import argparse
import importlib
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from .wandb_journal import CheckpointedRun, checkpoint_training, journal_context, preserve_rng, run_identity

from tqdm.auto import tqdm

from .config import DataConfig, add_data_extra_args, assoc_recall_kwargs, max_example_len, parse_range, range_max, split_sizes
from .data import CharTokenizer, NeedleDataset, answer_sources, answer_targets, collate_examples, generate_example, needle_queries
from .mqar import atomic_mqar, query_evaluation
from .attention_controls import attention_state, configure_attention, validate_attention_control
from .mkvt_pairing import PairedQueryDataset, PairBatchSampler, collate_pairs
from .mkvt_auxiliary import build_auxiliary, validate_auxiliary
from .resume import (finish_preempted, install_stop_handlers, load_resume, loader_gen_state, mark_done,
                     resume_path, rng_state, save_resume, set_loader_gen_state, set_rng_state, stop_requested, observe_preemption)

torch = None
F = None
DataLoader = None


def main(*, args=None, factory=None, training=None) -> None:
    args = parse_args() if args is None else args
    install_stop_handlers()
    cfg = DataConfig(
        task=args.task,
        haystack=args.haystack,
        train_examples=args.train_examples,
        context_length=parse_range(args.context_length),
        num_needles=parse_range(args.num_needles),
        needle_length=parse_range(args.needle_length),
        max_seq_len=args.max_seq_len,
        payload_vocab_size=args.payload_vocab_size,
        seed=args.seed,
        **assoc_recall_kwargs(args),
    )
    if max_example_len(cfg) > cfg.max_seq_len:
        raise ValueError(f"max generated sequence length {max_example_len(cfg)} exceeds max_seq_len={cfg.max_seq_len}")
    short_cur = (Curriculum.for_mkvt_short(cfg, args.epochs, args.language_stage_epochs,
                                         args.stage_tail, args.stage_gate)
                 if args.mkvt_short_curriculum else None)
    tokenizer = CharTokenizer(cfg)
    if atomic_mqar(cfg) and args.vt_lm_loss:
        raise ValueError("Atomic MQAR supervises query answers only; --vt-lm-loss must be 0")
    if args.dry_run:
        print_dry_run(cfg, tokenizer)
        return

    datasets = {s: (PairedQueryDataset if args.mkvt_paired_queries and s == 'train' else NeedleDataset)(cfg, s, tokenizer)
                for s in ("train", "val")}
    load_torch()
    set_seed(args.seed)
    device = choose_device(args.device)
    model_kwargs = model_config(args, tokenizer.vocab_size)
    make_model = load_factory(args.model_factory) if factory is None else factory
    model = make_model(pad_id=tokenizer.pad_id, **model_kwargs).to(device)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        print(f"warm start: loaded model from {args.init_ckpt}")
    if args.generation_examples < 1 or (hasattr(model, "mem_trace") and args.locality_examples < 1):
        raise ValueError("generation metrics (and SSA retention metrics) require at least one validation example")
    params = num_parameters(model)
    auxiliary = build_auxiliary(args, model)
    parameters = list(model.parameters()) + ([] if auxiliary is None else list(auxiliary.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    train_loader = make_loader(datasets["train"], tokenizer.pad_id, args.batch_size, shuffle=True,
                               seed=args.seed,equal_length=args.equal_length_batches)
    val_loader = make_loader(datasets["val"], tokenizer.pad_id, args.batch_size, shuffle=False, seed=args.seed + 1)
    target_loader = val_loader if args.eval_final_task else None
    language_loader = language_eval_loader(cfg, short_cur, args, tokenizer) if args.eval_language else None
    print_run_summary(cfg, model_kwargs, params, device, tokenizer, args)
    rpath = resume_path(args.save_dir, args.wandb_name)
    resume_ck = load_resume(rpath, args.resume)
    validate_vt_answer_weight(args, resume_ck)
    validate_lr_schedule(args, resume_ck)
    validate_mkvt_curriculum_resume(args, resume_ck)
    validate_curriculum_memory(args, resume_ck)
    validate_attention_control(args, resume_ck)
    validate_auxiliary(args, resume_ck)
    if resume_ck is not None and args.mkvt_tokenization != resume_ck['args'].get('mkvt_tokenization', 'legacy'):
        raise ValueError('MKVT tokenization differs from the checkpoint; use a new run identity')
    if resume_ck is not None:
        model.load_state_dict(resume_ck["model_state_dict"])
        optimizer.load_state_dict(resume_ck["opt_state_dict"])
        if auxiliary is not None:
            auxiliary.load_state_dict(resume_ck['auxiliary_state_dict'])
    training_state = resume_ck.get('training_state') if resume_ck is not None else None
    if training_state is not None and training is None:
        raise ValueError('This checkpoint requires its original training protocol')
    if training is not None:
        if resume_ck is not None and training_state is None:
            raise ValueError('Training protocol state is missing from the resume checkpoint')
        training.bind(model, args, training_state)
    configure_attention(model, args, resume_ck['epoch'] if resume_ck else 0)

    with wandb_context(args, cfg, model_kwargs, params,
                       resume_id=resume_ck.get("wandb_id") if resume_ck else None,
                       checkpoint_path=rpath, resume_ck=resume_ck) as run:
        if resume_ck and resume_ck.get("wandb_history", {}).get("finished"):
            return  # Final model and metrics are durable; the context only finishes their upload.
        if run is not None:
            run.define_metric("global_step")
            run.define_metric("*", step_metric="global_step")
            if args.wandb_watch:
                run.watch(model, log="gradients", log_freq=args.wandb_watch_freq)

        step = 0
        stop_hits = 0
        groups, gstate = noise_groups(model), {}
        cur = None
        val_ds = datasets["val"]
        if args.curriculum:
            make = (Curriculum.for_chain if getattr(args, "chain_curriculum", False)
                    else Curriculum.for_evictions if args.curriculum_evict
                    else partial(Curriculum.for_task, ladder_triggered=args.ladder_triggered))
            cur = short_cur if short_cur is not None else make(
                cfg, args.chunk_size, getattr(args, 'curriculum_mem_chunks', 0) or args.mem_chunks,
                args.window_chunks, args.stage_gate, args.stage_max_epochs)
            train_loader, val_loader, val_ds = stage_loaders(cfg, cur.overrides, 0, tokenizer, args.batch_size, args.seed,
                                                           args.mkvt_paired_queries,args.equal_length_batches)
            print(f"curriculum stages: {cur.summary}")
        fixed_k = 0                                   # 0 = gated pacing, or nothing to pace
        if args.stage_schedule == "fixed":
            if cur is not None:
                fixed_k, plan = fixed_stage_plan(len(cur.stages), args.epochs, args.stage_tail)
                print(f"fixed stage schedule: K={fixed_k} epochs per non-final stage, plan={plan}")
            print("fixed stage schedule: --stop-at-exact ignored (arm parity needs the full epoch budget)")

        def checkpoint(epoch, **status):
            checkpoint_training(rpath, {
                "epoch": epoch, "wandb_id": run.id if run is not None else None,
                "args": vars(args), "model_state_dict": model.state_dict(),
                "opt_state_dict": optimizer.state_dict(),
                **({'training_state': training.state_dict()} if training is not None else {}),
                **({"auxiliary_state_dict": auxiliary.state_dict()} if auxiliary is not None else {}),
                "loop": {"step": step, "stop_hits": stop_hits, "gstate": gstate,
                         "cur": (cur.stage, cur.epochs_here, cur.gate_hits) if cur is not None else None,
                         "train_gen": loader_gen_state(train_loader), "rng": rng_state()}}, run, **status)

        start_epoch = 1
        if resume_ck is not None:                              # loop-carried state (see needle_task.resume)
            lp = resume_ck["loop"]
            step, stop_hits = lp["step"], lp["stop_hits"]
            gstate.clear(); gstate.update(lp["gstate"])
            if cur is not None:
                cur.stage, cur.epochs_here, cur.gate_hits = lp["cur"]
                train_loader, val_loader, val_ds = stage_loaders(cfg, cur.overrides, cur.stage, tokenizer,
                    args.batch_size,args.seed,args.mkvt_paired_queries,args.equal_length_batches)
            set_loader_gen_state(train_loader, lp["train_gen"])
            set_rng_state(lp["rng"])
            start_epoch = resume_ck["epoch"] + 1
            print(f"[resume] {args.wandb_name}: continuing at epoch {start_epoch}/{args.epochs} "
                  f"(step {step}, stage {cur.stage if cur is not None else '-'})", flush=True)
        epoch = start_epoch - 1
        training_complete = bool(resume_ck and resume_ck.get("wandb_history", {}).get("training_complete"))
        if isinstance(run, CheckpointedRun):
            checkpoint(epoch, training_complete=training_complete)  # Persist identity before epoch 1.
        for epoch in range(start_epoch, start_epoch if training_complete else args.epochs + 1):
            early_stop = False
            configure_attention(model, args, epoch)
            if args.fresh_data:
                train_loader.dataset.refresh(epoch)
            if args.lr_decay != "none" or getattr(args, "lr_hold_epochs", 0):
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * schedule_factor(args, epoch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t_ep = time.time()
            if training is not None:
                training.begin_epoch(epoch, cur)
                train_loss, step, tr = training.train_epoch(model, train_loader, optimizer, device,
                                                           step, run, args, epoch)
            else:
                train_loss, step, tr = train_epoch(model, train_loader, optimizer, device, step, run, args.log_every,
                                               epoch, args.epochs, not args.no_progress, args.noise_every, groups,
                                               gstate, args.grad_checkpoint, args.grad_clip,
                                               args.vt_lm_loss, tokenizer.pad_id,
                                               vt_answer_weight(args, train_loader.dataset.cfg.task), auxiliary,
                                               (args.mkvt_source_weight, args.mkvt_second_weight)
                                               if train_loader.dataset.cfg.task == 'lm_vt' else (0., 0.))
            t_ep = time.time() - t_ep
            mem_gb = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            val = evaluate_teacher_forced(model, val_loader, device, args.eval_batches, epoch, args.epochs,
                                          not args.no_progress, auxiliary)
            metrics = {
                "global_step": step,
                "epoch": epoch,
                "train/lr": optimizer.param_groups[0]["lr"],
                "train/loss_epoch": train_loss,
                "train/token_acc": tr["token_acc"],
                "train/exact": tr["exact"],
                "train/epoch_time": t_ep,
                "train/peak_mem_gb": mem_gb,
                "train/cur_mem_gb": torch.cuda.memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
                "val/loss": val["loss"],
                "val/token_acc": val["token_acc"],
                "val/exact": val["exact"],
                **({"val/ppl": math.exp(val["loss"])} if args.task == "lm_text" else {}),
            }
            metrics.update({f'train/{k}': v for k, v in tr.items() if k.startswith(('aux_', 'main_', 'answer_', 'text_', 'grad_'))})
            if training is not None:
                metrics.update({k if '/' in k else f'train/{k}': v for k, v in tr.items()})
                with preserve_rng():
                    metrics.update(training.evaluate_extra(model, val_loader, device, args, epoch))
                training.observe_epoch(metrics)
            metrics.update({f'val/{k}': v for k, v in val.items() if k.startswith(('aux_', 'text_'))})
            if 'paired_different_fraction' in tr:
                metrics['train/paired_different_fraction'] = tr['paired_different_fraction']
                metrics['train/unique_contexts'] = len(train_loader.dataset) // 2
            if args.attention_control != 'standard':
                mode, multiplier = attention_state(args)
                metrics.update({'train/attention_multiplier': multiplier,
                                'train/norm_softmax_active': int(mode == 'norm_softmax')})
            if target_loader is not None:
                with preserve_rng():
                    target = evaluate_teacher_forced(model, target_loader, device, args.eval_batches,
                                                     epoch, args.epochs, not args.no_progress, auxiliary)
                metrics.update({f"val_target/{k}": v for k, v in target.items()})
            if language_loader is not None:                  # does task training erode plain-prose modeling?
                with preserve_rng():
                    language = evaluate_teacher_forced(model, language_loader, device, args.eval_batches,
                                                       epoch, args.epochs, not args.no_progress)
                metrics.update({"val_language/loss": language["loss"], "val_language/ppl": math.exp(language["loss"])})
            loc_str = ""
            loc = None
            if hasattr(model, "mem_trace"):
                loc = evaluate_needle_locality(model, val_ds, device, args.locality_examples)
                metrics.update({f"val/{k}": v for k, v in loc.items()})
                loc_str = (f" needle[mem/win/lost]={loc['needle_memory']:.2f}/{loc['needle_window']:.2f}/"
                           f"{loc['needle_lost']:.2f} acc[mem/win/lost]={loc['acc_memory']:.2f}/"
                           f"{loc['acc_window']:.2f}/{loc['acc_lost']:.2f}")
            stage_str = ""
            if cur is not None:
                metrics.update({"train/stage": cur.stage, "train/stage_len": cur.length})
                if args.eval_final_task:
                    active = train_loader.dataset.cfg
                    metrics.update({"train/stage_context": active.context_length,
                                    "train/stage_pairs": active.num_pairs,
                                    "train/stage_eligible": active.num_triggered})
                stage_str = f" stage={cur.stage}({cur.length}t)"
                # --curriculum-evict gates EVERY model (SSA included) on val/exact: acc_memory is
                # blind to a FIFO-collapsed scorer on easy stages (recency == relevance there).
                gate = val[args.stage_gate_metric] if args.curriculum_evict else \
                    (loc["acc_memory"] if loc is not None else val["exact"])
                if args.stage_gate_source == 'validation':
                    gate = val[args.stage_gate_metric] if cur.is_task_stage else float('-inf')
                cap = (cur.budgets[cur.stage] if cur.budgets is not None else
                       args.language_stage_epochs if not cur.is_task_stage else 0)
                patience = args.stage_gate_patience if cur.is_task_stage else 1
                hits = cur.gate_hits + 1 if gate >= cur.gate else 0
                scheduled = fixed_k or (cap if cur.budgets is not None and not cur.is_task_stage else 0)
                if scheduled:                         # fixed: the gate is telemetry, the clock advances
                    metrics["train/stage_would_advance"] = float(not cur.final and hits >= patience)
                    adv, forced = cur.advance_scheduled(scheduled, gate), False
                else:
                    adv, forced = cur.advance_if(gate, cap or None, patience)
                if adv:
                    train_loader, val_loader, val_ds = stage_loaders(cfg, cur.overrides, cur.stage, tokenizer, args.batch_size, args.seed,
                        args.mkvt_paired_queries,args.equal_length_batches)
                    metrics["train/stage_forced"] = float(forced)
                    print(f"stage -> {cur.stage} ({cur.length} tokens)"
                          + (" [SCHEDULED]" if scheduled else
                             (" [FORCED by stage-max-epochs]" if forced else "")))
            if run is not None:
                run.log(metrics)
            print(f"epoch={epoch}{stage_str} train_loss={train_loss:.4f} train_exact={tr['exact']:.4f} "
                  f"val_loss={val['loss']:.4f} val_token_acc={val['token_acc']:.4f} "
                  f"val_exact={val['exact']:.4f}{loc_str}")
            if target_loader is not None:
                print(f"final_target_exact={target['exact']:.4f} final_target_loss={target['loss']:.4f}")
            if language_loader is not None:
                print(f"language_loss={language['loss']:.4f}")
            # fixed mode never stops early: comparable arms must spend the whole budget
            if args.stop_at_exact > 0 and args.stage_schedule == "gated" and (cur is None or cur.final):
                stop_hits = stop_hits + 1 if val["exact"] >= args.stop_at_exact else 0
                if stop_hits >= args.stop_patience:
                    if run is not None:
                        run.log({"global_step": step, "train/early_stop_epoch": epoch})
                    print(f"early stop at epoch {epoch}: val_exact >= {args.stop_at_exact} for {args.stop_patience} consecutive epochs")
                    early_stop = True
            training_complete = early_stop or epoch == args.epochs
            why = stop_requested() or (f"--exit-after-epoch {epoch}" if epoch == args.exit_after_epoch else None)
            if rpath is not None and (isinstance(run, CheckpointedRun) or early_stop
                                      or (args.ckpt_every and epoch % args.ckpt_every == 0) or why):
                checkpoint(epoch, training_complete=training_complete)
            if why:
                finish_preempted(run, why)
            if early_stop:
                break

        # once, on the trained model: AR exact + decode latency as its own timed benchmark
        # (per-epoch generation polluted training wall-clock: assoc's variable answer starts
        # collapse decode batches to ~1, and each SSA decode step re-solves the mask)
        t_gen = time.time()
        gstats = {}
        gen = 0.0 if args.task == "lm_text" or (args.task == "mqar" and not atomic_mqar(cfg)) else \
            evaluate_generation(model, datasets["val"] if target_loader is not None else val_ds,
                                tokenizer, device, args.generation_examples,
                                not args.no_progress, split="val", stats=gstats)
        t_gen = time.time() - t_gen
        pos = gstats.get("pos_hit", 0) / max(gstats.get("pos_n", 0), 1)
        live = gstats.get("live_hit", 0) / max(gstats.get("live_n", 0), 1)
        if run is not None:
            run.log({"global_step": step, "final/generation_exact": gen,
                     "final/generation_pos_acc": pos, "final/generation_pos_acc_live": live,
                     "final/generation_time_s": t_gen})
        print(f"final_generation_exact={gen:.4f} final_generation_pos_acc={pos:.4f} "
              f"pos_acc_live={live:.4f} ({args.generation_examples} examples, {t_gen:.1f}s)")

        if args.lm_samples:
            model.eval()                                      # lm_text skips the gen eval above
            from .data import _lm_corpus, _lm_vt_docs
            docs = (_lm_vt_docs(cfg.text_path, "val", cfg.lm_min_doc_chars)
                    if cfg.lm_split_docs else _lm_corpus(cfg.text_path))
            log_lm_samples(sample_lm(lambda ids, fresh=False: model_logits(model, ids), docs,
                                     tokenizer, device, args.lm_samples, args.lm_sample_prompt,
                                     args.lm_sample_chars, args.lm_sample_temp), run, step)

        # mixed-chain alias runs: the pooled final eval mixes 1-hop with 3-hop examples, so it is
        # not a fixed-depth number — re-run generation at each FIXED chain length on never-seen
        # data (train split at seed+7777, the khop_per_k convention)
        if args.task == "alias_chain" and isinstance(cfg.chain_length, tuple):
            for v in range(1, cfg.chain_length[1] + 1):
                ccfg = replace(cfg, chain_length=v, seed=cfg.seed + 7777,
                               train_examples=args.generation_examples)
                cst = {}
                cgen = evaluate_generation(model, NeedleDataset(ccfg, "train", tokenizer),
                                           tokenizer, device, args.generation_examples,
                                           not args.no_progress, split="val", stats=cst)
                clive = cst.get("live_hit", 0) / max(cst.get("live_n", 0), 1)
                if run is not None:
                    run.log({"global_step": step, f"final/chain{v}_exact": cgen,
                             f"final/chain{v}_pos_acc_live": clive})
                print(f"final_chain{v}_exact={cgen:.4f} pos_acc_live={clive:.4f}")

        save_checkpoint(model, args, auxiliary,
                        training_state=training.state_dict() if training is not None else None)
        if isinstance(run, CheckpointedRun):
            checkpoint(epoch, training_complete=True, finished=True)
    if not isinstance(run, CheckpointedRun):
        mark_done(rpath, epoch)


def language_eval_stage(cfg: DataConfig, curriculum, args) -> tuple[dict, int]:
    """The last plain-language stage of an lm_vt curriculum: its DataConfig overrides and stage index,
    so val_language/* is measured on exactly the held-out set the language phase itself validated on."""
    if cfg.task != "lm_vt" or not args.curriculum:
        raise ValueError("--eval-language needs the lm_vt two-phase curriculum")
    cur = curriculum if curriculum is not None else Curriculum.for_task(
        cfg, args.chunk_size, args.mem_chunks, args.window_chunks, args.stage_gate, args.stage_max_epochs,
        getattr(args, "ladder_triggered", False))
    stage = max(i for i, s in enumerate(cur.stages) if s.get("task") == "lm_text")
    return cur.stages[stage], stage


def language_eval_loader(cfg: DataConfig, curriculum, args, tokenizer: CharTokenizer) -> DataLoader:
    overrides, stage = language_eval_stage(cfg, curriculum, args)
    dataset = NeedleDataset(replace(cfg, **overrides, seed=cfg.seed + 7919 * stage), "val", tokenizer)
    return make_loader(dataset, tokenizer.pad_id, args.batch_size, False, args.seed + stage + 1)


def make_loader(dataset, pad_id: int, batch_size: int, shuffle: bool, seed: int,
                equal_length: bool = False) -> DataLoader:
    if equal_length:
        from .slm.thesis_batching import make_equal_length_loader
        return make_equal_length_loader(dataset,pad_id,batch_size,shuffle,seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    if isinstance(dataset, PairedQueryDataset):
        if not shuffle:
            raise ValueError('Paired-query loader is training-only')
        return DataLoader(dataset, batch_sampler=PairBatchSampler(len(dataset), batch_size, generator),
                          generator=generator, collate_fn=partial(collate_pairs, pad_id=pad_id))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, collate_fn=partial(collate_examples, pad_id=pad_id))


def train_epoch(model, loader, optimizer, device, step: int, run, log_every: int, epoch: int, epochs: int,
                show_progress: bool, noise_every: int = 0, groups: dict | None = None,
                gstate: dict | None = None, grad_checkpoint: bool = False,
                grad_clip: float = 1.0, vt_lm_loss: float = 0.0, pad_id: int = 0,
                answer_weight: float = 1.0, auxiliary=None, auxiliary_weights=(0., 0.)) -> tuple[float, int]:
    model.train()
    if auxiliary is not None:
        auxiliary.train()
    total_loss = 0.0
    paired_different = 0
    auxiliary_totals = {}
    counts = [0, 0, 0, 0]                        # answer tokens correct/total, exact, examples
    bar = tqdm(loader, desc=f"train {epoch}/{epochs}", disable=not show_progress, leave=False)
    for batch_idx, batch in enumerate(bar, start=1):
        observe_preemption(run)
        input_ids = batch["input_ids"].to(device)
        target_ids = answer_targets(batch, input_ids)
        answer_mask = batch["answer_mask"].to(device)
        if noise_every and (step + 1) % noise_every == 0 and input_ids.size(0) >= 2:
            h = input_ids.size(0) // 2
            gn = grad_noise_probe(tuple(
                (lambda s=s: causal_answer_loss(model_logits(model, input_ids[s], grad_checkpoint), target_ids[s], answer_mask[s]))
                for s in (slice(0, h), slice(h, 2 * h))), h, groups, gstate)
            if run is not None:
                run.log({"global_step": step + 1, **gn})
        active_auxiliary = auxiliary is not None and any(auxiliary_weights)
        if active_auxiliary:
            logits, hidden = model(input_ids, grad_checkpoint=grad_checkpoint, return_hidden=True)
        else:
            logits = model_logits(model, input_ids, grad_checkpoint)
        answer_loss = causal_answer_loss(logits, target_ids, answer_mask)
        loss = vt_training_loss(answer_loss,
                                logits, input_ids, answer_mask, pad_id, vt_lm_loss, answer_weight)
        if auxiliary is not None:
            diagnostics = {'main_loss': loss.detach(), 'answer_loss': answer_loss.detach()}
            if vt_lm_loss:
                diagnostics['text_loss'] = (loss.detach() - answer_weight * answer_loss.detach()) / vt_lm_loss
            if active_auxiliary:
                extra, values = auxiliary.loss(hidden, batch, *auxiliary_weights)
                loss = loss + extra
                diagnostics.update({f'aux_{k}': v for k, v in values.items()})
            for key, value in diagnostics.items():
                auxiliary_totals[key] = auxiliary_totals.get(key, 0.) + float(value) * input_ids.size(0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            norm = torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']]
                                                 if auxiliary is not None else model.parameters(), grad_clip)
            if auxiliary is not None:
                auxiliary_totals['grad_norm_preclip'] = auxiliary_totals.get('grad_norm_preclip', 0.) + float(norm) * input_ids.size(0)
        optimizer.step()
        total_loss += loss.item()
        tc, tn, ec, en = answer_counts(logits.detach(), target_ids, answer_mask)
        counts = [c + d for c, d in zip(counts, (tc, tn, ec, en))]
        paired_different += batch.get('paired_different_count', 0)
        step += 1
        if run is not None and log_every > 0 and step % log_every == 0:
            run.log({"global_step": step, "train/loss": loss.item(), "train/lr": optimizer.param_groups[0]["lr"]})
        bar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{total_loss / batch_idx:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")
    tr = {"token_acc": counts[0] / max(counts[1], 1), "exact": counts[2] / max(counts[3], 1)}
    tr.update({k: v / max(counts[3], 1) for k, v in auxiliary_totals.items()})
    if isinstance(getattr(loader, 'dataset', None), PairedQueryDataset):
        tr['paired_different_fraction'] = paired_different / max(counts[3], 1)
    return total_loss / max(len(loader), 1), step, tr


def evaluate_teacher_forced(model, loader, device, max_batches: int | None, epoch: int, epochs: int,
                            show_progress: bool, auxiliary=None) -> dict[str, float]:
    model.eval()
    if auxiliary is not None:
        auxiliary.eval()
    total_loss = total_tokens = correct_tokens = exact = count = batches = 0
    auxiliary_totals = {}
    active_auxiliary = auxiliary is not None and loader.dataset.cfg.task == 'lm_vt'
    total = len(loader) if max_batches is None else min(len(loader), max_batches)
    with torch.no_grad():
        bar = tqdm(loader, total=total, desc=f"val {epoch}/{epochs}", disable=not show_progress, leave=False)
        for batch_idx, batch in enumerate(bar):
            if max_batches is not None and batch_idx >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            target_ids = answer_targets(batch, input_ids)
            answer_mask = batch["answer_mask"].to(device)
            if active_auxiliary:
                logits, hidden = model(input_ids, return_hidden=True)
                _, values = auxiliary.loss(hidden, batch, 1., 1.)
                for key, value in values.items():
                    auxiliary_totals[key] = auxiliary_totals.get(key, 0.) + float(value) * input_ids.size(0)
                auxiliary_totals['text_loss'] = auxiliary_totals.get('text_loss', 0.) + float(
                    causal_text_loss(logits, input_ids, answer_mask, loader.dataset.tokenizer.pad_id)) * input_ids.size(0)
            else:
                logits = model_logits(model, input_ids)
            loss = causal_answer_loss(logits, target_ids, answer_mask)
            preds = logits[:, :-1].argmax(-1)
            targets = target_ids[:, 1:]
            mask = answer_mask[:, 1:]
            total_loss += loss.item()
            total_tokens += mask.sum().item()
            correct_tokens += ((preds == targets) & mask).sum().item()
            exact += sum(bool(torch.equal(preds[i][mask[i]], targets[i][mask[i]])) for i in range(len(preds)))
            count += len(preds)
            batches += 1
            bar.set_postfix(loss=f"{total_loss / batches:.4f}", token_acc=f"{correct_tokens / max(total_tokens, 1):.4f}")
    return {"loss": total_loss / max(batches, 1), "token_acc": correct_tokens / max(total_tokens, 1),
            "exact": exact / max(count, 1),
            **{k if k == 'text_loss' else f'aux_{k}': v / max(count, 1) for k, v in auxiliary_totals.items()}}


def evaluate_needle_locality(model, dataset, device, examples: int) -> dict[str, float]:
    """SSA retention plus answer accuracy attributed to its corresponding source-token bucket."""
    model.eval()
    C, w = model.cfg.chunk_size, model.cfg.window_chunks
    size = {"memory": 0, "window": 0, "lost": 0}
    answer_size = {"memory": 0, "window": 0, "lost": 0}
    hit = {"memory": 0, "window": 0, "lost": 0}; n = 0
    with torch.no_grad():
        for i in range(min(examples, len(dataset))):
            item = dataset[i]
            ids = item["input_ids"].to(device)[None]
            logits, trace = model(ids, return_trace=True); trace = trace[:, 0]
            kstar = min((item["answer_start"] - 1) // C, trace.size(0) - 1)      # chunk that predicts answer
            mem_starts = set(trace[kstar].tolist()) - {-1}
            def bucket(start, k):
                j = (start + k) // C
                return "window" if j >= kstar - w else ("memory" if j * C in mem_starts else "lost")

            for ap, start, length in needle_queries(item):
                kstar = min((ap - 1) // C, trace.size(0) - 1)
                mem_starts = set(trace[kstar].tolist()) - {-1}
                for k in range(length):
                    size[bucket(start, k)] += 1; n += 1
            preds = logits[0, :-1].argmax(-1)
            targets = item.get("target_ids", item["input_ids"])
            for ap, src in answer_sources(item):
                if "answer_source_map" in item:
                    kstar = min((ap - 1) // C, trace.size(0) - 1)
                    mem_starts = set(trace[kstar].tolist()) - {-1}
                b = bucket(src, 0); answer_size[b] += 1
                hit[b] += int(preds[ap - 1] == targets[ap].to(device))
    return {**{f"needle_{b}": size[b] / max(n, 1) for b in size},
            **{f"acc_{b}": hit[b] / max(answer_size[b], 1) for b in size}}


SET_ANSWER_TASKS = frozenset({"ruler_vt"})
# Tasks whose answer is a SET, not a sequence: RULER-VT asks for ALL variable names bound to the
# queried value, so any order is correct. The generators still emit ONE canonical order (chain
# order) because teacher forcing needs a sequence, which makes teacher-forced val/exact a LOWER
# BOUND on set accuracy (a correct set in the wrong order scores 0) while generation exact is the
# honest set metric. The curriculum keeps gating on teacher-forced val/exact, exactly as before.


def answer_matches(task: str, decoded: str, target: str) -> bool:
    """Generation scoring: exact string equality, except set-answer tasks compare the whitespace-
    token MULTISET — order-insensitive, but a duplicated or omitted name still fails. Shared by
    every generation path (needle_task.train and experiments.parallel_train)."""
    if task in SET_ANSWER_TASKS:
        return sorted(decoded.split()) == sorted(target.split())
    return decoded == target


def evaluate_generation(model, dataset, tokenizer: CharTokenizer, device, examples: int,
                        show_progress: bool, split: str = "val",
                        stats: dict | None = None) -> float:
    """Returns sequence-exact match. `stats` (optional dict): filled with pos_hit/pos_n, the
    per-POSITION match counts over answer characters — the source benchmark's native metric for
    per-position tasks (khop supervises ~254 positions per sequence, so sequence-exact compounds
    a 0.4% per-token deficit into a 0.39 headline; 2026-08-12)."""
    model.eval()
    if atomic_mqar(dataset.cfg):
        return query_evaluation(dataset, examples, device, lambda ids, items: model_logits(model, ids), stats)
    correct = 0; total = min(examples, len(dataset)); groups = {}
    for i in range(total):
        item = dataset[i]
        groups.setdefault((item["answer_start"], len(item["answer"])), []).append(item)
    with torch.no_grad():
        bar = tqdm(groups.values(), desc=f"{split} generation", disable=not show_progress, leave=False)
        seen = 0
        for items in bar:
            ids = torch.stack([x["input_ids"][:x["answer_start"]] for x in items]).to(device)
            for _ in items[0]["answer"]:
                ids = torch.cat([ids, model_logits(model, ids)[:, -1].argmax(-1, keepdim=True)], 1)
            for row, item in zip(ids[:, -len(items[0]["answer"]):], items):
                dec = tuple(row.tolist()) if isinstance(item['answer'], tuple) else tokenizer.decode(row.tolist())
                correct += answer_matches(dataset.cfg.task, dec, item["answer"])
                if stats is not None:
                    stats["pos_hit"] = stats.get("pos_hit", 0) + sum(a == b for a, b in zip(dec, item["answer"]))
                    stats["pos_n"] = stats.get("pos_n", 0) + len(item["answer"])
                    # the khop paper's metric EXCLUDES null (dead-walk ~) targets "to avoid
                    # inadvertently over-estimating performance" (2402.09268 App. C.1) -- live-only:
                    stats["live_hit"] = stats.get("live_hit", 0) + sum(a == b for a, b in zip(dec, item["answer"]) if b != "~")
                    stats["live_n"] = stats.get("live_n", 0) + sum(b != "~" for b in item["answer"])
            seen += len(items); bar.set_postfix(exact=f"{correct / seen:.4f}")
    return correct / max(total, 1)


def generate(model, prefix: list[int], steps: int, device) -> list[int]:
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    for _ in range(steps):
        next_id = model_logits(model, ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
    return ids[0, -steps:].tolist()


LM_TASKS = frozenset({"lm_text", "lm_vt", "ruler_vt"})


def sample_lm(step_logits, docs, tokenizer, device, n, prompt_chars, gen_chars, temp, seed=1234):
    """--lm-samples: free-running samples on the trained model, one per row of the returned
    [(prompt, continuation)] list. Prompts are val-doc prefixes; the continuation is sampled at
    temperature `temp` (argmax at 0). `step_logits(ids, fresh=...)` is the caller's OWN
    generation forward (full-prefix re-forward; fresh=True on a new prompt so bounded-memory
    arms rebuild membership state) — the sample shows what the trained read path produces,
    eviction included. Fixed internal seed: identical prompts across arms and run seeds, so the
    logged tables compare eyeball-to-eyeball."""
    rng = random.Random(seed)
    rows = []
    with torch.no_grad():
        for _ in range(n):
            prompt = docs[rng.randrange(len(docs))][:prompt_chars]
            ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
            for t in range(gen_chars):
                logits = step_logits(ids, fresh=(t == 0))[:, -1].float()
                nxt = (logits.argmax(-1, keepdim=True) if temp <= 0
                       else torch.multinomial(torch.softmax(logits / temp, -1), 1))
                ids = torch.cat([ids, nxt], 1)
            rows.append((prompt, tokenizer.decode(ids[0, len(prompt):].tolist())))
    return rows


def log_lm_samples(samples, run, step):
    """Print each sample and, with wandb live, log them as the final/lm_samples table."""
    for i, (pr, cont) in enumerate(samples):
        print(f"[lm-sample {i}] prompt={pr!r} -> {cont!r}")
    if run is not None:
        import wandb
        run.log({"global_step": step, "final/lm_samples":
                 wandb.Table(columns=["prompt", "continuation"], data=[list(s) for s in samples])})


class Curriculum:
    """Difficulty curriculum replacing oracle warmup: staged values of the task's
    length-driving knob, starting where everything fits the no-eviction capacity
    (M+w+1 chunks -- SSA is exactly full attention there, so the backbone read path
    trains before any eviction decision exists) and doubling to the target. The knob is
    context_length for copy/cued/add and NUM_PAIRS for assoc_recall (its length is
    pair-count-driven). Advance when the trainer-supplied metric clears `gate` for its
    requested patience, or force-advance at the trainer-supplied stage cap. The recipe
    stays label-free: recovery is on from epoch 1 and wakes up naturally as stages
    introduce evictions with short credit horizons first.

    Each stage is a dict of DataConfig overrides (`stage_loaders` applies it), so a curriculum
    can change more than one knob -- or the task itself: lm_vt runs a TWO-PHASE curriculum,
    plain-language lm_text (scaling context) first, then the VT task (scaling num_pairs) at
    full context. `is_task_stage` marks the second phase; token training gates recovery off
    during language by default and can opt in with `--recovery-language`."""

    def __init__(self, stages: list[dict], gate: float, max_epochs: int, budgets: list[int] | None = None):
        self.stages = stages                                  # per stage: DataConfig-override dict
        self.budgets = budgets                                # optional stage caps; final stage uses all remaining epochs
        self.stage, self.epochs_here, self.gate_hits = 0, 0, 0
        self.gate, self.max_epochs = gate, max_epochs

    @classmethod
    def for_mkvt_short(cls, cfg: DataConfig, epochs: int, language_epochs: int,
                       tail: int, gate: float) -> "Curriculum":
        """Original MKVT syntax/targets; fixed language prefix, gated retrieval with stage caps."""
        k, p = cfg.num_triggered, cfg.num_pairs
        if (cfg.task != 'lm_vt' or cfg.context_length != 1024 or (k,p) not in
                ((4,16),(4,24),(8,8),(16,16)) or cfg.chain_length != 1 or
                cfg.alias_query != 'name' or cfg.key_length != 3 or cfg.value_length != 2):
            raise ValueError('Short MKVT curriculum requires an original 1024-character MKVT target')
        if language_epochs < 1:
            raise ValueError('Short MKVT curriculum requires positive --language-stage-epochs')
        tasks = [(128,2,2), (256,4,4), (512,min(k,8),8)]
        if p == 24:
            tasks.append((1024,4,16))
        tasks.append((1024,k,p))
        _, budgets = fixed_stage_plan(len(tasks), epochs-3*language_epochs, tail)
        stages = [dict(task='lm_text',context_length=length,lm_split_docs=True)
                  for length in (256,512,1024)]
        stages += [dict(task='lm_vt',context_length=length,num_triggered=eligible,num_pairs=pairs)
                   for length,eligible,pairs in tasks]
        return cls(stages, gate, epochs, [language_epochs]*3+budgets)

    @classmethod
    def for_task(cls, cfg: DataConfig, chunk: int, mem_chunks: int, window_chunks: int,
                 gate: float, max_epochs: int, ladder_triggered: bool = False) -> "Curriculum":
        cap = (mem_chunks + window_chunks + 1) * chunk        # tokens with no eviction anywhere
        if cfg.task in ("lm_vt", "ruler_vt"):                  # TWO-PHASE: teach
            tgt_ctx = range_max(cfg.context_length)           # language, then ask for the var results
            ctx, stages = min(cap, tgt_ctx), []               # phase 1: plain lm_text, scale context;
            while True:                                        # lm_split_docs -> train-only (no VT val leak)
                stages.append({"task": "lm_text", "context_length": ctx, "lm_split_docs": True})
                if ctx >= tgt_ctx:
                    break
                ctx = min(ctx * 2, tgt_ctx)
            if ladder_triggered:                              # all-queryable JOINT ladder (2026-09-01):
                if cfg.task != "lm_vt":                       # t{K}p{K} cells otherwise cold-start at
                    raise ValueError("--ladder-triggered is an lm_vt knob")   # full load (v0 = K);
                tgt = range_max(cfg.num_pairs)                # the t16p16 tx autopsy: train==val~0.03,
                if range_max(cfg.num_triggered) != tgt:       # loss flat — never fit under cold start
                    raise ValueError("--ladder-triggered needs num_triggered == num_pairs")
                v = min(4, tgt)
                while True:
                    stages.append({"task": cfg.task, "context_length": tgt_ctx,
                                   "num_pairs": v, "num_triggered": v})
                    if v >= tgt:
                        break
                    v = min(v * 2, tgt)
                return cls(stages, gate, max_epochs)
            if cfg.task == "lm_vt":                           # phase 2: VT at full context, scale chains
                knob, tgt, v = "num_pairs", range_max(cfg.num_pairs), max(range_max(cfg.num_triggered), 2)
            else:                                             # ruler_vt: one real chain, so the knob is
                knob, tgt, v = "vt_chains", cfg.vt_chains, 1  # RULER's distractor count (1 = official)
            while True:                                       # (a context-length curriculum is infeasible:
                stages.append({"task": cfg.task, "context_length": tgt_ctx, knob: v})
                if v >= tgt:                                  # the fixed injection can't fit short stages)
                    break
                v = min(v * 2, tgt)
            return cls(stages, gate, max_epochs)
        if cfg.task == "assoc_recall":
            pw, g = cfg.key_length + cfg.value_length, range_max(cfg.pair_gap)
            target = range_max(cfg.num_pairs)
            b0 = (cap - g) // (pw + g)                        # worst-case B*pw + (B+1)*g <= cap
            b0 = max(b0, range_max(cfg.num_triggered), cfg.query_min_trailing_pairs + 1)
            vals, param = [min(b0, target)], "num_pairs"
        elif cfg.task == "alias_chain":                       # scale the CHAIN count, structure fixed
            sw = max(cfg.key_length + cfg.value_length, 2 * cfg.key_length) \
                + (len(cfg.alias_marker) if cfg.haystack == "noise_text" else 0)
            g = max(range_max(cfg.pair_gap), 1)               # alias gaps clamp to >= 1
            ell = range_max(cfg.chain_length)
            target = range_max(cfg.num_pairs)
            b0 = (cap - g) // max(ell * (sw + g), 1)          # worst-case B*ell stmts + gaps <= cap
            b0 = max(b0, range_max(cfg.num_triggered))
            vals, param = [min(b0, target)], "num_pairs"
        else:
            target = range_max(cfg.context_length)
            vals, param = [min(cap, target)], "context_length"
        while vals[-1] < target:
            vals.append(min(vals[-1] * 2, target))
        # Stages carry their task explicitly (a data no-op: it equals the run task) so
        # is_task_stage can distinguish language stages from task stages for EVERY curriculum
        # shape — the untagged form made is_task_stage False for all single-phase tasks,
        # silently zeroing retention metrics and forcing every stage advance to the epoch cap
        # (bbmatch pilot regression, 2026-07-23).
        return cls([{"task": cfg.task, param: v} for v in vals], gate, max_epochs)

    @classmethod
    def for_chain(cls, cfg: DataConfig, chunk: int, mem_chunks: int, window_chunks: int,
                  gate: float, max_epochs: int) -> "Curriculum":
        """Two-phase alias curriculum (2026-08-19, the bimodality fix): phase 1 = the proven
        E-ladder at CHAIN LENGTH 1 (master eviction on single-hop lookups — the sub-circuit
        every deeper hop composes), then one stage per additional hop depth at the full pair
        count. Alias-k seeds are bimodal because the multi-hop circuit assembles sequentially
        and abruptly; a fixed-depth run leaves stuck seeds on the partial-credit plateau with
        no gradient for the shallow sub-circuits. Sequential depth mastery is the curriculum
        form of the khop mixed-k lesson."""
        if cfg.task != "alias_chain":
            raise ValueError("the chain curriculum is defined for alias_chain")
        target = range_max(cfg.chain_length)
        if target < 2:
            raise ValueError("chain curriculum needs a target chain_length >= 2")
        cur1 = cls.for_evictions(replace(cfg, chain_length=1), chunk, mem_chunks,
                                 window_chunks, gate, max_epochs)
        stages = [{**s, "chain_length": 1} for s in cur1.stages]
        stages += [{"task": cfg.task, "num_pairs": range_max(cfg.num_pairs), "chain_length": v}
                   for v in range(2, target + 1)]
        return cls(stages, gate, max_epochs)

    @classmethod
    def for_evictions(cls, cfg: DataConfig, chunk: int, mem_chunks: int, window_chunks: int,
                      gate: float, max_epochs: int) -> "Curriculum":
        """E-curriculum: stage the task's length-driving knob by worst-case EVICTION BUDGET
        E = max(ceil(max_example_len / C) - w - M, 0) (ssa_parallel.replay's count) instead of
        by raw knob doublings. Rungs double E in {0, 1, 2, 4, ...} up to the target config's E;
        each rung's stage is the LARGEST knob value whose worst-case example still fits the
        budget; the target knob itself is the final stage. Rationale: for_task's knob doublings
        spend one stage at E == 0 and then jump — easy stages where recency == relevance let
        recovery credit reinforce FIFO while acc_memory looks fine; laddering E introduces
        selection pressure one budget doubling at a time (the trainers gate these stages on
        val/exact for the same reason: acc_memory is blind to the FIFO collapse). Stages fix
        the knob to an INT (a Range in cfg collapses for the stage; the final stage keeps the
        target's max). Rungs below the per-task feasibility floor are dropped and consecutive
        rungs that granularity maps to the same knob value are deduplicated. lm tasks keep
        for_task (their max_example_len IS the context truncation — no worst-case ladder)."""
        if cfg.task in ("lm_text", "lm_vt", "ruler_vt"):
            raise ValueError("E-curriculum is defined for the synthetic tasks")
        if cfg.task in ("assoc_recall", "alias_chain"):       # pair-count-driven lengths
            knob = "num_pairs"
            floor = max(range_max(cfg.num_triggered), cfg.query_min_trailing_pairs + 1)
        else:                                                 # copy/cued/add: context-driven
            knob, floor = "context_length", chunk
        target = range_max(getattr(cfg, knob))
        if target < floor:
            raise ValueError(f"target {knob}={target} is below the task floor {floor}")

        def evictions(v: int) -> int:                         # worst-case E at knob = v
            T = math.ceil(max_example_len(replace(cfg, **{knob: v})) / chunk)
            return max(T - window_chunks - mem_chunks, 0)

        def fit(budget: int) -> int | None:                   # largest v in [floor, target]
            if evictions(floor) > budget:                     # with E(v) <= budget; None when
                return None                                   # the rung is below the floor
            lo, hi = floor, target                            # E is nondecreasing in v: bisect
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if evictions(mid) <= budget else (lo, mid - 1)
            return lo

        rungs, e = [], 0
        while e < evictions(target):                          # 0, 1, 2, 4, ... strictly below E_target
            rungs.append(e)
            e = max(2 * e, 1)
        vals = [v for v in (fit(e) for e in rungs) if v is not None] + [target]
        vals = [v for i, v in enumerate(vals) if i == 0 or v != vals[i - 1]]   # granularity collapses rungs
        return cls([{"task": cfg.task, knob: v} for v in vals], gate, max_epochs)

    @property
    def overrides(self) -> dict:
        return self.stages[self.stage]

    @property
    def is_task_stage(self) -> bool:
        """True unless this stage is plain language modeling (lm_text): the lm_vt two-phase
        curriculum's warmup stages and pure-lm_text runs are the ONLY non-task stages. Every
        single-phase task curriculum stage is a task stage — gates and retention metrics live."""
        return self.stages[self.stage].get("task") != "lm_text"

    @property
    def lens(self) -> list:
        """The scaled value per stage (chains or context_length), for display / n_distill."""
        if self.budgets is not None:
            return [s['context_length'] for s in self.stages]
        return [s.get("num_pairs", s.get("vt_chains", s.get("context_length"))) for s in self.stages]

    @property
    def summary(self) -> str:
        """Readable stage list for logs (the lm_vt / ruler_vt phases mix units: context then chains)."""
        if self.budgets is not None:
            return str([{**stage,'epoch_cap':budget} for stage,budget in zip(self.stages,self.budgets)])
        vt_task = next((s["task"] for s in self.stages if s.get("task") in ("lm_vt", "ruler_vt")), None)
        if vt_task:
            lang = [s["context_length"] for s in self.stages if s.get("task") == "lm_text"]
            knob = "num_pairs" if vt_task == "lm_vt" else "vt_chains"
            vt = [s[knob] for s in self.stages if s.get("task") == vt_task]
            return f"language ctx {lang} -> vt chains {vt}"
        return str(self.lens)

    @property
    def length(self) -> int:
        return self.lens[self.stage]

    @property
    def final(self) -> bool:
        return self.stage == len(self.stages) - 1

    def advance_if(self, metric: float, max_epochs: int | None = None,
                   patience: int = 1) -> tuple[bool, bool]:
        """Advance after `patience` consecutive gate hits, or at the stage-local epoch cap."""
        if patience < 1 or (max_epochs is not None and max_epochs < 1):
            raise ValueError("curriculum patience and max_epochs must be positive")
        self.epochs_here += 1
        if self.final:
            return False, False
        self.gate_hits = self.gate_hits + 1 if metric >= self.gate else 0
        cap = self.max_epochs if max_epochs is None else max_epochs
        forced = self.epochs_here >= cap and self.gate_hits < patience
        if self.gate_hits >= patience or forced:
            self.stage += 1
            self.epochs_here = self.gate_hits = 0
            return True, forced
        return False, False

    def advance_scheduled(self, k: int, metric: float) -> bool:
        """--stage-schedule fixed: leave every non-final stage after exactly `k` epochs, whatever
        the gate says. `metric` only keeps gate_hits current so the gated path's streak stays
        observable as telemetry (train/stage_would_advance) -- it can NOT advance the stage, since
        identical schedules across arms are the entire point of fixed mode."""
        self.epochs_here += 1
        if self.final:
            return False
        self.gate_hits = self.gate_hits + 1 if metric >= self.gate else 0
        if self.epochs_here < k:
            return False
        self.stage += 1
        self.epochs_here = self.gate_hits = 0
        return True


def fixed_stage_plan(n_stages: int, epochs: int, tail: int) -> tuple[int, list[int]]:
    """--stage-schedule fixed: the deterministic per-stage epoch budget. Every non-final stage runs
    exactly K = max(1, (epochs - tail) // (n_stages - 1)) epochs and the integer slack accrues to
    the FINAL stage, which therefore gets >= tail epochs (the target-difficulty budget every run in
    a benchmark cell must share). n_stages < 2 -> no ladder to pace, K = 0 (no-op). A budget that
    cannot give each rung one epoch on top of the tail is a config error, not a run to degenerate."""
    if tail < 1:
        raise ValueError("--stage-tail must be positive (it is the epoch floor at the final stage)")
    if n_stages < 2:
        return 0, [epochs]
    if epochs - tail < n_stages - 1:
        raise ValueError(f"--epochs {epochs} cannot fit a {n_stages}-stage ladder with --stage-tail "
                         f"{tail}: needs >= {n_stages - 1 + tail} epochs (one per rung, plus the tail)")
    k = max(1, (epochs - tail) // (n_stages - 1))
    plan = [k] * (n_stages - 1) + [epochs - k * (n_stages - 1)]
    assert sum(plan) == epochs and plan[-1] >= tail
    return k, plan


def final_generation_dataset(cfg, cur, tokenizer, *, fixed_target=False):
    """Evaluate the requested final task even when training exhausts its budget earlier."""
    if cur is not None and not fixed_target:
        stage = len(cur.stages) - 1
        cfg = replace(cfg, **cur.stages[stage], seed=cfg.seed + 7919 * stage)
    return NeedleDataset(cfg, 'val', tokenizer)


def stage_loaders(cfg: DataConfig, overrides: dict, stage: int, tokenizer: CharTokenizer, batch_size: int, seed: int,
                  paired_queries: bool = False, equal_length: bool = False):
    """Fresh train/val datasets at a curriculum stage's DataConfig overrides (seed offset per stage)."""
    from dataclasses import replace
    load_torch()                                   # this module lazy-loads torch; callers may be external
    scfg = replace(cfg, **overrides, seed=cfg.seed + 7919 * stage)
    dsets = {s: (PairedQueryDataset if paired_queries and scfg.task == 'lm_vt' and s == 'train' else NeedleDataset)(scfg, s, tokenizer)
             for s in ("train", "val")}
    return (make_loader(dsets["train"], tokenizer.pad_id, batch_size, True, seed + stage,equal_length),
            make_loader(dsets["val"], tokenizer.pad_id, batch_size, False, seed + stage + 1),
            dsets["val"])


def grad_noise_probe(loss_halves, h: int, groups: dict, state: dict, decay: float = 0.9) -> dict:
    """Gradient noise scale -> critical batch size (McCandlish et al. 2018), per param group.

    loss_halves: two callables, each returning the trainer's training loss on one half
    (disjoint, h examples each) of the current batch. From E|G_b|^2 = |G|^2 + trSigma/b:
        trSigma = 2h*(S_h - S_2h),  |G|^2 = 2*S_2h - S_h,  bnoise = trSigma/|G|^2 ~ B_crit
    with S_h the mean squared grad-norm of the halves and S_2h that of their average.
    Instantaneous estimates are noisy (can go negative early); `bcrit` is the ratio of
    debiased EMAs of numerator and denominator (state persists across calls). Costs about
    one extra training step per probe; leaves .grad untouched (autograd.grad). Measured
    under live training mode, so dropout noise (if any) counts as gradient noise.
    """
    import torch                                   # this module lazy-loads torch; probe may be called from outside main
    uniq = {id(p): p for ps in groups.values() for p in ps}
    params = list(uniq.values())
    pos = {id(p): i for i, p in enumerate(params)}
    g1, g2 = (torch.autograd.grad(f(), params, allow_unused=True) for f in loss_halves)
    state["t"] = t = state.get("t", 0) + 1
    out = {}
    for name, ps in groups.items():
        s1 = s2 = dot = 0.0
        for p in ps:
            a, b = g1[pos[id(p)]], g2[pos[id(p)]]
            s1 += 0.0 if a is None else a.pow(2).sum().item()
            s2 += 0.0 if b is None else b.pow(2).sum().item()
            dot += 0.0 if a is None or b is None else (a * b).sum().item()
        sh, s2h = (s1 + s2) / 2, (s1 + 2 * dot + s2) / 4
        trsig, gsq = 2 * h * (sh - s2h), 2 * s2h - sh
        for key, val in (("tr", trsig), ("g", gsq)):
            state[f"{name}/{key}"] = decay * state.get(f"{name}/{key}", 0.0) + (1 - decay) * val
        debias = 1 - decay ** t
        tr_hat, g_hat = state[f"{name}/tr"] / debias, state[f"{name}/g"] / debias
        out.update({f"gnoise/{name}_trsigma": trsig, f"gnoise/{name}_gsq": gsq,
                    f"gnoise/{name}_bnoise": trsig / gsq if gsq > 0 else float("nan"),
                    f"gnoise/{name}_bcrit": tr_hat / g_hat if g_hat > 0 else float("nan")})
    return out


def noise_groups(model, extra_scorer=None) -> dict:
    """{all, scorer, backbone} param groups; `extra_scorer` = external scorer module (token arms)."""
    named = list(model.named_parameters())
    scorer = [p for n, p in named if "scorer" in n] + ([] if extra_scorer is None else list(extra_scorer.parameters()))
    groups = {"all": [p for _, p in named] + ([] if extra_scorer is None else list(extra_scorer.parameters()))}
    if scorer:
        groups.update({"scorer": scorer, "backbone": [p for n, p in named if "scorer" not in n]})
    return groups


def answer_counts_gpu(logits, ids, amask):
    """answer_counts as ONE device tensor [correct, total, exact, examples]: accumulate on GPU
    across the epoch and sync once at the end instead of four times per step.
    (Tensor-method-only: this module lazy-loads torch, and callers may be external.)"""
    preds, tgt, m = logits[:, :-1].argmax(-1), ids[:, 1:], amask[:, 1:]
    hit = (preds == tgt) & m
    out = ids.new_zeros(4)
    out[0], out[1], out[2], out[3] = hit.sum(), m.sum(), (hit.sum(1) == m.sum(1)).sum(), ids.size(0)
    return out


def answer_counts(logits, ids, amask) -> tuple[int, int, int, int]:
    """(correct answer tokens, answer tokens, exact matches, examples) — teacher-forced,
    computed on the TRAINING forward's logits so train-side accuracy is always visible."""
    return tuple(int(x) for x in answer_counts_gpu(logits, ids, amask))


def causal_answer_loss(logits, input_ids, answer_mask):
    logits = logits[:, :-1]
    targets = input_ids[:, 1:]
    mask = answer_mask[:, 1:]
    return F.cross_entropy(logits[mask], targets[mask])


def lr_factor(epoch: int, epochs: int, decay: str, min_frac: float) -> float:
    """Per-epoch multiplier on the base lr. 'none' = 1.0 always; 'cosine' = 1.0 at epoch 1
    decaying to min_frac at the final epoch (endpoints pinned by tests/test_lr_decay.py)."""
    if decay == "none" or epochs <= 1:
        return 1.0
    t = (epoch - 1) / (epochs - 1)
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * t))


def schedule_factor(args, epoch: int) -> float:
    """--lr-hold-epochs H: factor 1.0 through epoch H, then the ordinary schedule over the remaining
    epochs -- a longer language phase can precede the SAME cosine the shorter recipe used."""
    hold = getattr(args, "lr_hold_epochs", 0)
    if epoch <= hold:
        return 1.0
    return lr_factor(epoch - hold, args.epochs - hold, args.lr_decay, args.lr_min_frac)


def validate_lr_schedule(args, checkpoint=None):
    if not 0 <= args.lr_min_frac <= 1:
        raise ValueError("--lr-min-frac must be between 0 and 1")
    hold = getattr(args, "lr_hold_epochs", 0)
    if hold < 0 or hold >= args.epochs:
        raise ValueError("--lr-hold-epochs must be non-negative and smaller than --epochs")
    if args.lr_decay != "none" and (not math.isfinite(args.lr) or args.lr <= 0 or args.epochs < 1):
        raise ValueError("Cosine decay requires a finite positive --lr and at least one epoch")
    if checkpoint is not None:
        old = checkpoint["args"]
        if args.lr_decay != "none" or old.get("lr_decay", "none") != "none" or hold or old.get("lr_hold_epochs", 0):
            defaults = {"lr_decay": "none", "lr_min_frac": 0.05, "lr_hold_epochs": 0}
            for key in ("lr_decay", "lr", "lr_min_frac", "epochs", "lr_hold_epochs"):
                if getattr(args, key) != old.get(key, defaults.get(key)):
                    raise ValueError(f"{key} differs from the resume checkpoint; use a new run identity")


def validate_curriculum_memory(args, checkpoint):
    if checkpoint is None:
        return
    old = checkpoint['args']
    if getattr(args,'equal_length_batches',False) != old.get('equal_length_batches',False):
        raise ValueError('Training batching differs from checkpoint')
    current = getattr(args, 'curriculum_mem_chunks', 0) or args.mem_chunks
    previous = old.get('curriculum_mem_chunks', 0) or old.get('mem_chunks')
    if (args.curriculum or old.get('curriculum', False)) and current != previous:
        raise ValueError('Effective curriculum memory capacity differs from checkpoint')
    if (args.curriculum or old.get('curriculum', False)) and \
            getattr(args,'stage_gate_patience',1) != old.get('stage_gate_patience',1):
        raise ValueError('Curriculum gate patience differs from checkpoint')
    if args.curriculum or old.get('curriculum',False):
        for key,default in (('stage_gate_source','legacy'),('stage_gate_metric','exact')):
            if getattr(args,key,default) != old.get(key,default):
                raise ValueError(f'Curriculum {key} differs from checkpoint')
    if getattr(args, 'thesis_spec', None) != old.get('thesis_spec'):
        raise ValueError('Thesis experiment specification differs from checkpoint')


def validate_mkvt_curriculum_resume(args, checkpoint):
    if checkpoint is None:
        return
    old = checkpoint['args']
    if args.mkvt_short_curriculum != old.get('mkvt_short_curriculum', False):
            raise ValueError('MKVT curriculum differs from the resume checkpoint; use a new run identity')
    if args.mkvt_short_curriculum:
        for key in ('epochs','language_stage_epochs','stage_tail','stage_gate','stage_schedule',
                    'context_length','num_pairs','num_triggered','seed','stop_at_exact',
                    'query_predictability','trigger_token','fresh_data','train_examples',
                    'lm_min_doc_chars','lm_split_docs','text_path','eval_final_task'):
            if getattr(args,key) != old.get(key):
                raise ValueError(f'{key} differs from the resume checkpoint; use a new run identity')
        if getattr(args, 'lm_name_randomize', 0.0) != old.get('lm_name_randomize', 0.0):   # option newer than some checkpoints
            raise ValueError('lm_name_randomize differs from the resume checkpoint; use a new run identity')
        if getattr(args, 'eval_language', False) != old.get('eval_language', False):
            raise ValueError('eval_language differs from the resume checkpoint; use a new run identity')


def vt_answer_weight(args, task):
    """Use the active dataset task: lm_text curriculum stages retain their original loss."""
    return args.vt_answer_weight if task in ("lm_vt", "ruler_vt") else 1.0


def validate_vt_answer_weight(args, checkpoint=None):
    if not math.isfinite(args.vt_answer_weight) or args.vt_answer_weight <= 0:
        raise ValueError("--vt-answer-weight must be finite and positive")
    if args.vt_answer_weight != 1 and args.task not in ("lm_vt", "ruler_vt"):
        raise ValueError("--vt-answer-weight requires lm_vt or ruler_vt")
    if checkpoint is not None and args.vt_answer_weight != checkpoint["args"].get("vt_answer_weight", 1.0):
        raise ValueError("--vt-answer-weight differs from the resume checkpoint; use a new run identity")


def vt_training_loss(answer_loss, logits, input_ids, answer_mask, pad_id, lm_weight, answer_weight=1.0):
    """Weight only the main answer CE; callers retain raw losses for metrics and recovery."""
    loss = answer_loss if answer_weight == 1 else answer_weight * answer_loss
    if lm_weight:
        loss = loss + lm_weight * causal_text_loss(logits, input_ids, answer_mask, pad_id)
    return loss


def causal_text_loss(logits, input_ids, answer_mask, pad_id):
    """--vt-lm-loss: language-model loss over the NON-answer, non-pad positions, added as a
    SEPARATE term (both terms are means, so the short answer keeps its full gradient scale).
    Raw answer losses used by recovery, evaluation, and the stop gate stay answer-only.
    Returns zero when no such position exists (lm_text stages: the answer mask already covers
    the whole sequence, so language stages are untouched). Motivation (2026-08-25): 80 epochs
    of answer-only task loss erased the language phase's LM ability in every architecture —
    the free-running samples came out as task-format babble."""
    import torch.nn.functional as F  # External token trainers may not have run load_torch().
    mask = (~answer_mask[:, 1:]) & (input_ids[:, 1:] != pad_id)
    if not bool(mask.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits[:, :-1][mask], input_ids[:, 1:][mask])


def model_logits(model, input_ids, grad_checkpoint: bool = False):
    output = model(input_ids, grad_checkpoint=True) if grad_checkpoint else model(input_ids)
    return output.logits if hasattr(output, "logits") else output


def num_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def load_factory(path: str):
    module, name = path.split(":", 1)
    return getattr(importlib.import_module(module), name)


def choose_device(name: str) -> torch.device:
    if name != "auto":
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: torch.cuda.is_available() is false (no GPU visible or a CPU-only torch build).")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError(mps_unavailable_reason())
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print(mps_unavailable_reason())
    return torch.device("cpu")


def load_torch() -> None:
    global torch, F, DataLoader
    import torch as torch_module
    import torch.nn.functional as functional
    from torch.utils.data import DataLoader as data_loader

    torch = torch_module
    F = functional
    DataLoader = data_loader


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mps_unavailable_reason() -> str:
    if not torch.backends.mps.is_built():
        return "MPS unavailable: this PyTorch build was not built with MPS enabled."
    return "MPS unavailable: torch.backends.mps.is_available() is false on this machine."


def model_config(args: argparse.Namespace, vocab_size: int) -> dict:
    mode, multiplier = attention_state(args)
    return {
        "vocab_size": vocab_size,
        "max_seq_len": args.max_seq_len,
        "n_layers": args.n_layers,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "d_ff": args.d_ff,
        "dropout": args.dropout,
        "rope_theta": args.rope_theta,
        "input_conv_width": getattr(args, "input_conv_width", 0),   # getattr: checkpoints predate the option
        "chunk_size": args.chunk_size,
        "mem_chunks": args.mem_chunks,
        "window_chunks": args.window_chunks,
        "ste_temp": args.ste_temp,
        "position_mode": args.position_mode,
        "seg_bias": getattr(args, "seg_bias", True),
        "evict_mode": getattr(args, "evict_mode", "learned"),
        "evict_delay": getattr(args, "evict_delay", 0),      # getattr: foreign namespaces and pre-delay checkpoints
        "kv_dtype": getattr(args, "kv_dtype", "float32"),    # getattr: checkpoints predate the storage-precision option
        "gdn_chunk": getattr(args, "gdn_chunk", 64),         # getattr: foreign namespaces (token_train/grpo/oracle/
        "gdn_block": getattr(args, "gdn_block", 8),          # parallel_train/extrapolate) and old checkpoints
        "gdn_cache_w": getattr(args, "gdn_cache_w", 64),     # replay through here without these attrs; every
        "gdn_evict": getattr(args, "gdn_evict", "betae"),    # factory swallows the extras via **_ignored
        "gdn_read": getattr(args, "gdn_read", "rms"),
        **({'attention_mode': mode, 'attention_multiplier': multiplier}
           if mode != 'standard' or multiplier != 1 else {}),
    }


def wandb_context(args: argparse.Namespace, cfg: DataConfig, model_kwargs: dict, params: int,
                  resume_id: str | None = None, checkpoint_path=None, resume_ck=None):
    if not args.wandb:
        return nullcontext(None)
    import wandb

    config = {
        **{f"data_{k}": v for k, v in asdict(cfg).items()},
        **{f"model_{k}": v for k, v in model_kwargs.items()},
        "model_parameters": params,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "device": args.device,
        "seed": args.seed,
    }
    # every remaining trainer flag, verbatim (2026-08-31: the curated dict above hid
    # anneal_restarts / vt_lm_loss from wandb, so run vintages could not be told apart
    # by config)
    config.update({k: v for k, v in vars(args).items()
                   if k not in config and isinstance(v, (int, float, str, bool, type(None)))})
    if checkpoint_path:
        config.update(logging_checkpointed=True, logging_file_stream_interval_s=30, logging_console="slurm")
    if checkpoint_path and getattr(args, "wandb_watch", False):
        raise ValueError("--wandb-watch bypasses checkpointed logging; disable it for resumable runs")
    with preserve_rng():
        if checkpoint_path:
            resume_id = run_identity(checkpoint_path, resume_ck, args.resume)
        raw = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name,
            mode=args.wandb_mode,
            config=config,
            job_type="train",
            save_code=True,
            settings=wandb.Settings(console="off", x_file_stream_transmit_interval=30) if checkpoint_path else None,
            **({"id": resume_id, "resume": "must" if resume_ck or not checkpoint_path else "allow"}
               if resume_id else {}),
        )
    return journal_context(raw, checkpoint_path, resume_ck) if checkpoint_path else raw


def save_checkpoint(model, args: argparse.Namespace, auxiliary=None, *, training_state=None) -> None:
    """Save the final model state_dict + the full args dict to {save_dir}/{name}.pt, one file per run."""
    if not args.save_dir:
        return
    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.wandb_name or time.strftime('run-%Y%m%d-%H%M%S')}.pt"
    save_resume(path, {"model_state_dict": model.state_dict(), "args": vars(args),
                      **({'training_state': training_state} if training_state is not None else {}),
                      **({"auxiliary_state_dict": auxiliary.state_dict()} if auxiliary is not None else {})})
    print(f"saved checkpoint to {path}")


def print_dry_run(cfg: DataConfig, tokenizer: CharTokenizer) -> None:
    print(f"config={cfg}")
    print(f"split_sizes={split_sizes(cfg.train_examples, cfg.split_ratios, cfg.val_examples)}")
    if cfg.mkvt_tokenization != 'legacy':
        print(f'MKVT {cfg.mkvt_tokenization}: vocabulary={tokenizer.vocab_size}; displayed <K:...>/<V:...> are single tokens')
        dataset = NeedleDataset(replace(cfg, train_examples=5), 'train', tokenizer)
        for i in range(5):
            sample = dataset[i]
            print(tokenizer.decode(sample['input_ids'].tolist()))
        return
    if atomic_mqar(cfg):
        print(f"atomic vocabulary size={tokenizer.vocab_size}; random_filler={cfg.mqar_random_filler}; targets separate from inputs")
        dataset = NeedleDataset(replace(cfg, train_examples=5), "train", tokenizer)
        for i in range(5):
            item = dataset[i]
            print({k: item[k].tolist() for k in ("input_ids", "target_ids", "answer_mask")})
        return
    print(f"vocab={tokenizer.stoi}")
    for i in range(5):
        print(generate_example(cfg, random.Random(cfg.seed + i)).sequence)


def print_run_summary(cfg: DataConfig, model_kwargs: dict, params: int, device, tokenizer: CharTokenizer, args: argparse.Namespace) -> None:
    sizes = split_sizes(cfg.train_examples, cfg.split_ratios, cfg.val_examples)
    print(
        "\n".join(
            [
                f"device={device} parameters={params:,} seed={args.seed}",
                f"task={cfg.task} haystack={cfg.haystack} vocab_size={tokenizer.vocab_size}",
                f"splits=train:{sizes['train']} val:{sizes['val']} test:{sizes['test']} batch_size={args.batch_size} epochs={args.epochs}",
                f"context_length={cfg.context_length} num_needles={cfg.num_needles} needle_length={cfg.needle_length} max_seq_len={cfg.max_seq_len}",
                f"model=layers:{model_kwargs['n_layers']} d_model:{model_kwargs['d_model']} heads:{model_kwargs['n_heads']} d_ff:{model_kwargs['d_ff']} dropout:{model_kwargs['dropout']}",
            ]
        )
    )


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["copy", "add", "sum_mod", "assoc_recall", "cued_copy", "alias_chain", "lm_text", "lm_vt", "s_niah", "khop", "ruler_vt", "mqar", "ngram_lookup"], default="copy")
    p.add_argument("--init-ckpt", default="")               # warm start: load model state from a checkpoint
                                                            # (same arch + lm-family tokenizer)
    p.add_argument("--haystack", choices=["filler", "noise_same_vocab", "noise_separate_vocab", "noise_text"], default="filler")
    p.add_argument("--train-examples", type=int, default=10_000)
    p.add_argument("--context-length", default="128")
    p.add_argument("--num-needles", default="1")
    p.add_argument("--needle-length", default="4")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--payload-vocab-size", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--stop-at-exact", type=float, default=0.0)   # >0: early-stop once val exact holds >= this
    p.add_argument("--stop-patience", type=int, default=5)       # ...for this many consecutive epochs
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-decay", choices=["none", "cosine"], default="none",
                   help="Per-epoch schedule: --lr at epoch 1 to lr * lr-min-frac at the final epoch")
    p.add_argument("--lr-min-frac", type=float, default=0.05)
    p.add_argument("--lr-hold-epochs", type=int, default=0)   # hold the base lr this many epochs, then run the schedule over the rest
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--model-factory", default="needle_task.model:build_model")
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--n-heads", type=int, default=12)
    p.add_argument("--d-ff", type=int, default=2560)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument('--mkvt-paired-queries', action='store_true')
    p.add_argument('--mkvt-auxiliary', action='store_true', help='Install training-only MKVT heads, including in zero-weight controls')
    p.add_argument('--mkvt-aux-dim', type=int, default=128)
    p.add_argument('--mkvt-source-weight', type=float, default=0.)
    p.add_argument('--mkvt-second-weight', type=float, default=0.)
    p.add_argument('--attention-control', choices=['standard', 'norm_softmax', 'heat'], default='standard')
    p.add_argument('--attention-warmup-epochs', type=int, default=15)
    p.add_argument('--attention-start-multiplier', type=float, default=24.0)
    p.add_argument("--rope-theta", type=float, default=10_000.0)
    p.add_argument("--input-conv-width", type=int, default=0)  # dense Transformer: causal depthwise conv on embeddings (0 = off)
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--mem-chunks", type=int, default=64)
    p.add_argument("--kv-dtype", choices=["float32", "bfloat16"], default="float32")  # SSA K/V storage precision
    p.add_argument("--window-chunks", type=int, default=4)
    p.add_argument("--ste-temp", type=float, default=1.0)
    p.add_argument("--position-mode", choices=["original", "reindex"], default="original")
    p.add_argument("--evict-mode", choices=["learned", "recency"], default="learned")
    p.add_argument("--gdn-chunk", type=int, default=64)      # GDN scan chunk: numerics/speed, not the cache grid
    p.add_argument("--gdn-block", type=int, default=8)       # HOLA admission block (paper's C=256 as an ablation)
    p.add_argument("--gdn-cache-w", type=int, default=64)    # HOLA residents per layer
    p.add_argument("--gdn-evict", choices=["betae", "recency", "enorm", "bvnorm", "none"], default="betae")
                                                            # surprise score; "none" = pure-GDN arm (no cache read)
    p.add_argument("--gdn-read", choices=["rms", "l2"], default="rms")
    p.add_argument("--eval-batches", type=int)
    p.add_argument("--eval-language", action="store_true")   # lm_vt curricula: held-out plain-prose LM loss every epoch
                                                             # (val_language/*), on the last language stage's data and seed
    p.add_argument("--eval-final-task", action="store_true",
                   help="Also evaluate the unchanged final MKVT distribution at every curriculum epoch")
    p.add_argument("--generation-examples", type=int, default=128)
    p.add_argument("--locality-examples", type=int, default=64)
    p.add_argument("--lm-samples", type=int, default=0)       # lm-family: free-running samples at the end
    p.add_argument("--lm-sample-prompt", type=int, default=128)
    p.add_argument("--lm-sample-chars", type=int, default=256)
    p.add_argument("--lm-sample-temp", type=float, default=1.0)  # T_e (sampling temperature); 0 = greedy
    p.add_argument("--vt-lm-loss", type=float, default=0.0)   # lm_vt/ruler_vt: weight of the added
                                                              # text LM loss term (0 = answer-only)
    p.add_argument("--vt-answer-weight", type=float, default=1.0,
                   help="Main task-answer CE weight; language warmup, text LM, and evaluation stay unchanged")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--noise-every", type=int, default=25)   # steps between gradient-noise-scale probes (0 = off)
    p.add_argument("--grad-checkpoint", action="store_true")  # per-block recompute (TransformerLM and SSAModel)
    p.add_argument("--fresh-data", action="store_true")     # resample the train set every epoch (val/test stay fixed)
    p.add_argument("--curriculum", action="store_true")     # length curriculum from (M+w+1)*C to context-length
    p.add_argument("--mkvt-short-curriculum", action="store_true",
                   help="Short-context MKVT retrieval with fixed language epochs, gated stage caps and a final-stage floor")
    p.add_argument("--curriculum-evict", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--curriculum-mem-chunks", type=int, default=0,
                   help="Pin the eviction curriculum capacity independently of the model (0 uses model capacity)")
    p.add_argument("--ladder-triggered", action="store_true")  # lm_vt all-queryable cells: ladder
                                                              # num_pairs AND num_triggered jointly
    p.add_argument("--chain-curriculum", action=argparse.BooleanOptionalAction, default=False)
                                                              # alias two-phase: E-ladder at chain 1,
                                                              # then one stage per hop depth
                                                            # eviction-budget curriculum (Curriculum.for_evictions):
                                                            # stages ladder E instead of the raw knob; implies
                                                            # --curriculum; stages gate on val/exact for ALL models.
                                                            # DEFAULT since 2026-07-27 (same ladder for SSA and
                                                            # transformer keeps the comparison fair); lm tasks
                                                            # fall back to their explicit --curriculum.
    p.add_argument("--stage-gate", type=float, default=0.8)  # advance when acc_memory (SSA) / val exact (transformer) clears this
    p.add_argument("--stage-gate-patience", type=int, default=1)
    p.add_argument("--stage-gate-metric", choices=['exact','token_acc'], default='exact')
    p.add_argument("--stage-gate-source", choices=['legacy','validation'], default='legacy',
                   help="validation uses answer metrics for task stages and epoch caps for language stages")
    p.add_argument("--equal-length-batches", action='store_true',
                   help="Train on exact-length groups, keeping all examples and partial batches")
    p.add_argument("--stage-max-epochs", type=int, default=40)  # force-advance cap per stage
    p.add_argument("--language-stage-epochs", type=int, default=0,
                   help="Language warmup stage cap; 0 uses --stage-max-epochs")
                                                            # (0.8/40: validated E-curriculum pacing; knob runs used 0.9/20)
    p.add_argument("--stage-schedule", choices=["gated", "fixed"], default="gated")
    p.add_argument("--stage-tail", type=int, default=40)    # epochs guaranteed at the FINAL stage
                                                            # 2026-07-28: gated advancement plus early
                                                            # stopping ended runs WITHIN ONE benchmark cell at different
                                                            # difficulty stages after different token budgets -- 16/144
                                                            # never reached target difficulty, so the cross-arm averages
                                                            # were averaging unlike things. "fixed" makes advancement
                                                            # deterministic instead of earned, giving every arm the same
                                                            # stage/epoch/token schedule: K = max(1, (epochs -
                                                            # stage_tail) // (n_stages - 1)) epochs per non-final stage,
                                                            # slack to the final stage, gates demoted to telemetry
                                                            # (train/stage_would_advance), --stop-at-exact ignored. The
                                                            # same uniform K applies to EVERY stage (lm_vt language
                                                            # phases included); --stage-gate/--stage-max-epochs (and
                                                            # token_train's --language-stage-epochs) are gated-only.
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", default="ssa")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-name")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="offline")
    p.add_argument("--wandb-watch", action="store_true")
    p.add_argument("--wandb-watch-freq", type=int, default=100)
    p.add_argument("--save-dir")
    p.add_argument("--ckpt-every", type=int, default=1,
                   help="Checkpoint cadence without W&B (0=off); resumable W&B saves every epoch")
    p.add_argument("--resume", choices=("auto", "never", "must"), default="auto")
    p.add_argument("--exit-after-epoch", type=int, default=0)   # TEST HOOK: behave as if killed after this epoch
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    add_data_extra_args(p)
    args = p.parse_args(argv)
    if args.curriculum_mem_chunks < 0:
        raise ValueError('--curriculum-mem-chunks must be nonnegative')
    if args.stage_gate_patience < 1:
        raise ValueError('--stage-gate-patience must be positive')
    validate_vt_answer_weight(args)
    validate_lr_schedule(args)
    validate_attention_control(args)
    validate_auxiliary(args)
    if args.mkvt_paired_queries and (args.task != 'lm_vt' or args.mkvt_tokenization != 'legacy'
            or args.chain_length != '1' or args.alias_query != 'name' or args.query_predictability != 1
            or args.batch_size < 2 or args.batch_size % 2 or args.train_examples % 2):
        raise ValueError('Paired queries need original single-binding MKVT, eligible name queries, and even batch/dataset sizes')
    if args.language_stage_epochs < 0 or (args.language_stage_epochs
                                          and args.task not in ("lm_vt", "ruler_vt")):
        raise ValueError("--language-stage-epochs must be nonnegative and requires lm_vt or ruler_vt")
    if args.lm_samples and args.task not in LM_TASKS:
        raise ValueError("--lm-samples needs an lm-family task (lm_text / lm_vt / ruler_vt)")
    if args.vt_lm_loss and args.task not in ("lm_vt", "ruler_vt"):
        raise ValueError("--vt-lm-loss adds text LM loss to the spliced-text tasks (lm_vt / "
                         "ruler_vt) only; lm_text already trains on every position")
    if args.curriculum_evict and args.task in ("lm_text", "lm_vt", "ruler_vt"):
        args.curriculum_evict = False                       # E-curriculum is synthetic-only; lm suites
                                                            # opt into their curricula via --curriculum
    if args.curriculum_evict:
        args.curriculum = True                              # the E-curriculum is a curriculum shape
    if args.mkvt_short_curriculum:
        if (args.stage_schedule != 'gated' or args.stop_at_exact != 0 or args.ladder_triggered
                or args.chain_curriculum or not 0 <= args.stage_gate <= 1):
            raise ValueError('Short MKVT curriculum requires gated pacing, a gate in [0,1], no early stop, and no other curriculum shape')
        args.curriculum = True
    if args.eval_final_task and (args.task != "lm_vt" or not args.curriculum):
        raise ValueError("--eval-final-task requires an lm_vt curriculum")
    return args


if __name__ == "__main__":
    main()
