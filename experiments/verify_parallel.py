"""Live verification of the parallel trainer against the sequential loop (wandb project: ssa).

lockstep (default): train through the parallel path (full recovery recipe) while auditing
every batch against the sequential forward on the same weights — mask agreement, logit gap,
loss gap, periodic gradient gap (on a throwaway model copy, under the sequential mask) — and
per-epoch val metrics from BOTH paths. If agreement pins at 1.0 and the gaps sit at float
noise for --iters conv, the sweep's conv arm is sequential training, live-verified.

bench: median wall-clock of a full training step (mask solve + forward + backward) for the
sequential loop vs the parallel path at each t. LM step only (no recovery search).

    uv run --no-sync python experiments/verify_parallel.py --mode lockstep --iters conv \
      --context-length 192 --epochs 8 --recovery-warmup 3 --device cpu
"""

from __future__ import annotations

import argparse
import copy
import itertools
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from needle_task.config import DataConfig, add_data_extra_args, assoc_recall_kwargs, max_example_len, parse_range
from needle_task.data import CharTokenizer, NeedleDataset
from needle_task.ssa import build_ssa_model
from needle_task.ssa_parallel import n_chunks, replay, decide_from, solve_mask, training_pass, forward_parallel
from needle_task.train import model_config, num_parameters, wandb_context
from tqdm import tqdm
from grpo_train import per_example_answer_loss, oracle_keep_from_spans, make_loader, evaluate as evaluate_seq
from parallel_train import (choose_device, evaluate as evaluate_par, needle_locality, oracle_forward,
                            recovery_credit, recovery_search, warmup_loss, parse_iters)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["lockstep", "bench", "race"], default="lockstep")
    p.add_argument("--task", default="copy"); p.add_argument("--haystack", default="filler")
    p.add_argument("--train-examples", type=int, default=400)
    p.add_argument("--context-length", default="192"); p.add_argument("--num-needles", default="1")
    p.add_argument("--needle-length", default="4"); p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--payload-vocab-size", type=int, default=10); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-layers", type=int, default=2); p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4); p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.0); p.add_argument("--rope-theta", type=float, default=10_000.0)
    p.add_argument("--chunk-size", type=int, default=8); p.add_argument("--mem-chunks", type=int, default=4)
    p.add_argument("--window-chunks", type=int, default=1); p.add_argument("--ste-temp", type=float, default=1.0)
    p.add_argument("--position-mode", choices=["original", "reindex"], default="original")
    p.add_argument("--epochs", type=int, default=8); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0); p.add_argument("--device", default="auto")
    p.add_argument("--iters", type=parse_iters, default="conv")
    p.add_argument("--sweep", choices=["jacobi", "gs"], default="jacobi")  # decision-channel update (see solve_mask)
    p.add_argument("--no-flex", action="store_true")                   # gather+SDPA fallback (torch builds that can't compile flex)
    p.add_argument("--cuda-graphs", action="store_true")               # semi arm: mask sweep as ONE captured graph
    p.add_argument("--ste", choices=["coupled", "coupled-noread", "detached"], default="coupled")
    p.add_argument("--grad-check-every", type=int, default=20)         # batches between gradient audits (0 = off)
    p.add_argument("--oracle-warmup", action="store_true", default=True)
    p.add_argument("--recovery-warmup", type=int, default=3)
    p.add_argument("--recovery-trigger", type=float, default=0.5)
    p.add_argument("--recovery-accept", type=float, default=0.9)
    p.add_argument("--recovery-weight", type=float, default=1.0)
    p.add_argument("--recovery-max", type=int, default=8)
    p.add_argument("--search-rows", type=int, default=256)
    p.add_argument("--credit-step", choices=["evict", "rerun", "both"], default="both")
    p.add_argument("--credit-advantage", choices=["uniform", "relative"], default="relative")
    p.add_argument("--multi-positive-recovery", action="store_true")
    p.add_argument("--bench-iters", default="1,2,3,conv")              # bench mode: hidden arms
    p.add_argument("--bench-reps", type=int, default=3)
    p.add_argument("--bench-arms", default="")                         # comma filter on arm names ("" = all)
    p.add_argument("--grad-checkpoint", action="store_true")           # recompute layer internals in backward (deep models)
    p.add_argument("--hidden-no-grad-checkpoint", action="store_true") # flex hidden arm keeps single-copy K/V
    p.add_argument("--race-arms", default="transformer,hidden")        # transformer | hidden (parallel optim) | token
    p.add_argument("--scorer-dim", type=int, default=128)              # token arm: head width
    p.add_argument("--scorer-layers", type=int, default=1)             # token arm: head depth
    p.add_argument("--stop-at-exact", type=float, default=0.95)
    p.add_argument("--stop-patience", type=int, default=5)
    p.add_argument("--wandb", action="store_true", default=True)
    p.add_argument("--wandb-project", default="ssa")
    p.add_argument("--wandb-entity"); p.add_argument("--wandb-name")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="offline")
    p.add_argument("--locality-examples", type=int, default=64)
    add_data_extra_args(p)
    return p.parse_args()


def make_baseline(args, tok, device):
    from needle_task.model import build_model
    return build_model(pad_id=tok.pad_id, **model_config(args, tok.vocab_size)).to(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def seq_decisions(sel_d, sel_ids, C):
    drop = sel_d.argmax(-1)
    return (sel_ids.gather(-1, drop[..., None]).squeeze(-1) // C).permute(1, 0)


def grad_gap(model, ids, loss_fn, C):
    """Max relative parameter-gradient gap, sequential vs parallel under the sequential mask,
    computed on a throwaway copy so the live optimizer state is untouched."""
    m = copy.deepcopy(model)
    logits_s, sel_d, sel_ids = m(ids, return_select=True)
    loss_fn(logits_s).backward()
    g_seq = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=False)
    mem = replay(ids.size(0), n_chunks(ids.size(1), C), m.cfg, ids.device,
                 decide_from(seq_decisions(sel_d.detach(), sel_ids, C)))
    logits_p, _, _ = training_pass(m, ids, mem)
    loss_fn(logits_p).backward()
    gap = 0.0
    for n, p in m.named_parameters():
        if n in g_seq:
            gap = max(gap, ((p.grad - g_seq[n]).abs().max() / (g_seq[n].abs().max() + 1e-12)).item())
    return gap


def lockstep(args, model, datasets, tok, device, run):
    C = model.cfg.chunk_size
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = make_loader(datasets["train"], tok.pad_id, args.batch_size, True, args.seed)
    val_loader = make_loader(datasets["val"], tok.pad_id, args.batch_size, False, args.seed + 1)
    step = 0
    for epoch in range(1, args.epochs + 1):
        rec_on = epoch > args.recovery_warmup
        model.train()
        t_epoch = time.perf_counter()
        for batch in tqdm(train_loader, desc=f"ep{epoch}", leave=False):
            ids = batch["input_ids"].to(device); amask = batch["answer_mask"].to(device)
            sync(device); t0 = time.perf_counter()
            if not rec_on and args.oracle_warmup:
                loss = warmup_loss(model, batch, ids, amask, C, device)[0]
                drifts = []
            else:
                mem, drifts = solve_mask(model, ids, args.iters, sweep=args.sweep)
                logits, sel_d, sel_ids, sel_scores = training_pass(
                    model, ids, mem, ste=args.ste, return_scores=True)
                per_ex = per_example_answer_loss(logits, ids, amask)
                loss = per_ex.mean()
                if rec_on:
                    truth = oracle_keep_from_spans(batch["needle_spans"], C, device)
                    L_rec, nt, nr, _, _ = recovery_credit(model, ids, amask, per_ex.detach(), sel_d, sel_ids,
                                                          C, args, device, mem, needle_starts=truth,
                                                          sel_scores=sel_scores)
                    loss = loss + args.recovery_weight * L_rec
            sync(device); t_fwd = time.perf_counter() - t0

            audit = {}                                                    # BEFORE opt.step: same weights both paths
            if rec_on or not args.oracle_warmup:
                with torch.no_grad():
                    sync(device); t0 = time.perf_counter()
                    logits_s, sel_d_s, sel_ids_s = model(ids, return_select=True)
                    sync(device); t_seq = time.perf_counter() - t0
                dec_seq = seq_decisions(sel_d_s, sel_ids_s, C)
                loss_s = per_example_answer_loss(logits_s, ids, amask).mean()
                audit = {"audit/mask_agreement": (mem.decisions == dec_seq).float().mean().item(),
                         "audit/logit_maxdiff": (logits - logits_s).abs().max().item(),
                         "audit/loss_absdiff": abs(loss_s.item() - per_ex.mean().item()),
                         "time/seq_forward_s": t_seq,
                         "train/drift_first": drifts[0] if drifts else 0.0,
                         "train/drift_last": drifts[-1] if drifts else 0.0,
                         "train/iters_used": len(drifts)}
                if args.grad_check_every and step % args.grad_check_every == 0:
                    v = model.cfg.vocab_size
                    audit["audit/grad_maxreldiff"] = grad_gap(
                        model, ids, lambda lg: torch.nn.functional.cross_entropy(
                            lg[:, :-1].reshape(-1, v), ids[:, 1:].reshape(-1)), C)

            sync(device); t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True); loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step(); step += 1
            sync(device); t_par = t_fwd + time.perf_counter() - t0
            if run is not None:
                run.log({"global_step": step, "train/loss": loss.item(), "time/parallel_step_s": t_par, **audit})
        mask_fn = lambda ids_: solve_mask(model, ids_, args.iters, sweep=args.sweep)[0]
        val_p = evaluate_par(model, val_loader, device, mask_fn)
        val_s = evaluate_seq(model, val_loader, device)
        loc = needle_locality(model, datasets["val"], device, args.locality_examples, mask_fn)
        row = {"global_step": step, "epoch": epoch, "time/epoch_s": time.perf_counter() - t_epoch,
               **{f"val/{k}_parallel": v for k, v in val_p.items()},
               **{f"val/{k}_sequential": v for k, v in val_s.items()},
               **{f"val/{k}": v for k, v in loc.items()}}
        if not rec_on and args.oracle_warmup:                    # warmup: read-path quality under the oracle mask
            row.update({f"val/oracle_{k}": v for k, v in
                        needle_locality(model, datasets["val"], device, args.locality_examples,
                                        mask_fn, oracle=True).items()})
        if run is not None:
            run.log(row)
        print(f"epoch={epoch} exact[par/seq]={val_p['exact']:.4f}/{val_s['exact']:.4f} "
              f"loss[par/seq]={val_p['loss']:.4f}/{val_s['loss']:.4f} "
              f"needle_mem={loc['needle_memory']:.2f} epoch_s={row['time/epoch_s']:.1f}")


def bench(args, model, datasets, tok, device, run):
    from needle_task.ssa_parallel import LocalScorer, TokenScorer
    from token_train import local_step, token_step
    C, v = model.cfg.chunk_size, model.cfg.vocab_size
    loader = make_loader(datasets["train"], tok.pad_id, args.batch_size, False, args.seed)
    ids = next(iter(loader))["input_ids"].to(device)
    loss_fn = lambda lg: torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, v), ids[:, 1:].reshape(-1))
    arms = [("transformer", None), ("transformer_ckpt", None), ("sequential", None),
            ("parallel-token-only", "par"), ("semi-parallel-token-only", "semi"),
            ("semi-centered", "semi_c")] + \
           [(f"hidden_t{t}", parse_iters(t)) for t in args.bench_iters.split(",")]
    if args.bench_arms:
        keep = args.bench_arms.split(",")
        arms = [(n, t) for n, t in arms if any(k in n for k in keep)]
    for name, t in arms:                              # t None -> plain m(ids) (transformer or sequential SSA)
        m = make_baseline(args, tok, device) if name.startswith("transformer") else copy.deepcopy(model)
        scorer = None
        if t in ("semi", "semi_c"):                  # semi_c: centered/advantage STE (one fused call)
            m.scorer = torch.nn.Identity()
            scorer = TokenScorer(m.cfg, dim=args.scorer_dim, layers=args.scorer_layers).to(device)
            gcache = {} if args.cuda_graphs and device.type == "cuda" else None
        elif t == "par":
            m.scorer = torch.nn.Identity()
            scorer = LocalScorer(m.cfg, radius=1, dim=args.scorer_dim, layers=args.scorer_layers).to(device)
        times, solve_times, iter_counts = [], [], []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            for rep in range(args.bench_reps + 1):
                sync(device); t0 = time.perf_counter()
                m.zero_grad(set_to_none=True)
                if t in ("semi", "semi_c"):
                    scorer.zero_grad(set_to_none=True)
                    loss_fn(token_step(m, scorer, ids, args.grad_checkpoint, gcache,
                                       ste_centered=(t == "semi_c"))[0]).backward()
                elif t == "par":
                    scorer.zero_grad(set_to_none=True)
                    loss_fn(local_step(m, scorer, ids, args.grad_checkpoint)[0]).backward()
                elif t is None:                                            # transformers or sequential SSA
                    gc = name == "transformer_ckpt" if name.startswith("transformer") else args.grad_checkpoint
                    loss_fn(m(ids, grad_checkpoint=gc)).backward()
                else:
                    sync(device); ts = time.perf_counter()
                    mem, drifts = solve_mask(m, ids, t, sweep=args.sweep)
                    sync(device); solve_dt = time.perf_counter() - ts
                    loss_fn(training_pass(m, ids, mem, ste=args.ste,
                                          grad_checkpoint=args.grad_checkpoint and
                                          not args.hidden_no_grad_checkpoint)[0]).backward()
                sync(device)
                if rep:                                                    # first rep = warmup
                    times.append(time.perf_counter() - t0)
                    if t not in (None, "semi", "semi_c", "par"):
                        solve_times.append(solve_dt); iter_counts.append(len(drifts))
        except torch.cuda.OutOfMemoryError:                                # arm doesn't fit this point:
            print(f"{name:26s} OOM")                                       # record and keep benching the rest
            if run is not None:
                run.summary[f"bench/{name}_oom"] = True
            del m, scorer
            torch.cuda.empty_cache()
            continue
        med = sorted(times)[len(times) // 2]
        mem_gb = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        detail = ""
        if solve_times:
            smed = sorted(solve_times)[len(solve_times) // 2]
            imed = sorted(iter_counts)[len(iter_counts) // 2]
            detail = f" solve={smed:.3f}s iters={imed}"
        print(f"{name:26s} step={med:.3f}s{detail} tokens/s={ids.numel() / med:,.0f} peak_mem={mem_gb:.2f}GB")
        if run is not None:
            row = {"bench/step_s": med, "bench/tokens_per_s": ids.numel() / med,
                   "bench/peak_mem_gb": mem_gb, "bench/arm": name}
            if solve_times:
                row.update({"bench/mask_solve_s": smed, "bench/iters_used": imed})
            run.log(row)
            run.summary[f"bench/{name}_step_s"] = med
            run.summary[f"bench/{name}_peak_mem_gb"] = mem_gb
            if solve_times:
                run.summary[f"bench/{name}_mask_solve_s"] = smed
                run.summary[f"bench/{name}_iters_used"] = imed


def race(args, cfg, datasets, tok, device):
    """Full-run convergence race: transformer baseline vs parallel-SSA recipe vs Route B (frozen
    local scores), identical data/config, one wandb run per arm. `time/train_elapsed_s` (training
    compute only, sync-timed, recovery included, eval excluded) is the x-axis for
    val/exact-vs-wall-clock; `train/examples_seen` for sample efficiency."""
    from needle_task.ssa_parallel import TokenScorer
    from token_train import token_mask_fn, token_step
    C = args.chunk_size
    for arm in args.race_arms.split(","):
        is_tf, is_frozen = arm == "transformer", arm == "token"
        random.seed(args.seed); torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        model = make_baseline(args, tok, device) if is_tf else \
            build_ssa_model(pad_id=tok.pad_id, **model_config(args, tok.vocab_size)).to(device)
        if is_frozen:
            model.scorer = torch.nn.Identity()
        scorer = TokenScorer(model.cfg, dim=args.scorer_dim, layers=args.scorer_layers).to(device) if is_frozen else None
        params = itertools.chain(model.parameters(), scorer.parameters()) if is_frozen else model.parameters()
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        train_loader = make_loader(datasets["train"], tok.pad_id, args.batch_size, True, args.seed)
        val_loader = make_loader(datasets["val"], tok.pad_id, args.batch_size, False, args.seed + 1)
        tag = "transformer" if is_tf else ("token" if is_frozen else f"hidden_t{args.iters}")
        args.wandb_name = f"race__{tag}__ctx{args.context_length}__s{args.seed}"
        n_params = num_parameters(model) + (num_parameters(scorer) if is_frozen else 0)
        print(f"[race:{args.wandb_name}] params={n_params:,}")
        t_train, step, stop_hits = 0.0, 0, 0
        with wandb_context(args, cfg, model_config(args, tok.vocab_size), n_params) as run:
            if run is not None:
                run.define_metric("global_step"); run.define_metric("*", step_metric="global_step")
            for epoch in range(1, args.epochs + 1):
                model.train()
                rec_on = epoch > args.recovery_warmup
                ep_trig = ep_rec = ep_true = 0; ep_iters = []
                for batch in tqdm(train_loader, desc=f"{arm} ep{epoch}", leave=False):
                    ids = batch["input_ids"].to(device); amask = batch["answer_mask"].to(device)
                    sync(device); t0 = time.perf_counter()
                    if is_tf:
                        loss = per_example_answer_loss(model(ids), ids, amask).mean()
                    elif not rec_on and args.oracle_warmup:
                        loss = warmup_loss(model, batch, ids, amask, C, device)[0]
                    elif is_frozen:
                        logits, mem, sel_d, sel_ids, sel_scores = token_step(
                            model, scorer, ids, return_scores=True)
                        per_ex = per_example_answer_loss(logits, ids, amask)
                        loss = per_ex.mean()
                        if rec_on:
                            truth = oracle_keep_from_spans(batch["needle_spans"], C, device)
                            L_rec, nt, nr, _, ntrue = recovery_credit(model, ids, amask, per_ex.detach(), sel_d, sel_ids,
                                                                      C, args, device, mem, needle_starts=truth,
                                                                      sel_scores=sel_scores)
                            loss = loss + args.recovery_weight * L_rec
                            ep_trig += nt; ep_rec += nr; ep_true += ntrue
                    else:
                        mem, drifts = solve_mask(model, ids, args.iters, sweep=args.sweep)
                        ep_iters.append(len(drifts))
                        logits, sel_d, sel_ids, sel_scores = training_pass(
                            model, ids, mem, ste=args.ste, return_scores=True)
                        per_ex = per_example_answer_loss(logits, ids, amask)
                        loss = per_ex.mean()
                        if rec_on:
                            truth = oracle_keep_from_spans(batch["needle_spans"], C, device)
                            L_rec, nt, nr, _, ntrue = recovery_credit(model, ids, amask, per_ex.detach(), sel_d, sel_ids,
                                                                      C, args, device, mem, needle_starts=truth,
                                                                      sel_scores=sel_scores)
                            loss = loss + args.recovery_weight * L_rec
                            ep_trig += nt; ep_rec += nr; ep_true += ntrue
                    opt.zero_grad(set_to_none=True); loss.backward()
                    if args.grad_clip > 0:
                        clip_params = itertools.chain(model.parameters(), scorer.parameters()) if is_frozen \
                            else model.parameters()
                        torch.nn.utils.clip_grad_norm_(clip_params, args.grad_clip)
                    opt.step(); step += 1
                    sync(device); t_train += time.perf_counter() - t0
                if is_tf:
                    val = evaluate_seq(model, val_loader, device)
                else:
                    if is_frozen:
                        scorer.eval()
                        mask_fn = lambda ids_: token_mask_fn(model, scorer, ids_)
                    else:
                        mask_fn = lambda ids_: solve_mask(model, ids_, args.iters, sweep=args.sweep)[0]
                    val = evaluate_par(model, val_loader, device, mask_fn)
                row = {"global_step": step, "epoch": epoch, "time/train_elapsed_s": t_train,
                       "train/examples_seen": epoch * len(datasets["train"]),
                       "train/peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
                       "train/cur_mem_gb": torch.cuda.memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
                       **{f"val/{k}": v for k, v in val.items()}}
                if not is_tf:
                    row.update({"train/rr": ep_trig / max(len(datasets["train"]), 1),
                                "train/cstar_precision": ep_true / max(ep_rec, 1),
                                **{f"val/{k}": v for k, v in
                                   needle_locality(model, datasets["val"], device,
                                                   args.locality_examples, mask_fn).items()}})
                    if ep_iters:                                 # Jacobi arms only; undefined for frozen
                        row["train/iters_used"] = sum(ep_iters) / len(ep_iters)
                    if not rec_on and args.oracle_warmup:        # warmup: read-path quality under the oracle mask
                        row.update({f"val/oracle_{k}": v for k, v in
                                    needle_locality(model, datasets["val"], device,
                                                    args.locality_examples, mask_fn, oracle=True).items()})
                    if is_frozen:
                        scorer.train()
                if run is not None:
                    run.log(row)
                print(f"[{arm}] epoch={epoch} val_exact={val['exact']:.4f} val_loss={val['loss']:.4f} "
                      f"train_elapsed={t_train:.1f}s")
                if args.stop_at_exact > 0:
                    stop_hits = stop_hits + 1 if val["exact"] >= args.stop_at_exact else 0
                    if stop_hits >= args.stop_patience:
                        if run is not None:
                            run.log({"global_step": step, "train/early_stop_epoch": epoch})
                        print(f"[{arm}] early stop at epoch {epoch}")
                        break


def main():
    args = parse_args()
    assert args.dropout == 0.0
    if args.no_flex:
        import needle_task.ssa_parallel as _sp
        _sp.FLEX_ENABLED = False
    cfg = DataConfig(task=args.task, haystack=args.haystack, train_examples=args.train_examples,
                     context_length=parse_range(args.context_length), num_needles=parse_range(args.num_needles),
                     needle_length=parse_range(args.needle_length), max_seq_len=args.max_seq_len,
                     payload_vocab_size=args.payload_vocab_size, seed=args.seed, **assoc_recall_kwargs(args))
    if max_example_len(cfg) > cfg.max_seq_len:
        raise ValueError("example length exceeds max_seq_len")
    tok = CharTokenizer(cfg)
    datasets = {s: NeedleDataset(cfg, s, tok) for s in ("train", "val")}
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = choose_device(args.device)
    model = build_ssa_model(pad_id=tok.pad_id, **model_config(args, tok.vocab_size)).to(device)
    if not args.wandb_name:
        args.wandb_name = f"{args.mode}__t{args.iters}__ctx{args.context_length}__s{args.seed}"
    args.epochs = args.epochs  # (wandb_context reads batch_size/epochs/lr/weight_decay off args)
    print(f"[verify:{args.mode}] device={device} params={num_parameters(model):,} iters={args.iters} "
          f"E={n_chunks(max_example_len(cfg), args.chunk_size) - args.window_chunks - args.mem_chunks}")
    if args.mode == "race":
        race(args, cfg, datasets, tok, device)
        return
    with wandb_context(args, cfg, model_config(args, tok.vocab_size), num_parameters(model)) as run:
        if run is not None:
            run.define_metric("global_step"); run.define_metric("*", step_metric="global_step")
        (lockstep if args.mode == "lockstep" else bench)(args, model, datasets, tok, device, run)


if __name__ == "__main__":
    main()
