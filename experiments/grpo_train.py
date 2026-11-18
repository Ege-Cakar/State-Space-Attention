"""GRPO selection-learning experiment.

Trains the SSA scorer (the eviction policy) with GRPO — critic-free, group-relative advantage —
instead of the STE. Each eviction is an action sampled from softmax(-scores / sample_temp); the
reward is the (negative) per-example answer loss; the baseline is the per-input group mean. The
backbone is trained by the LM loss through plain reads; the scorer is trained ONLY by the policy
gradient (its input is detached, reads are unweighted). A short warmup (argmin, or --oracle-warmup
to force-keep the needle and train the read path) precedes the policy. Dropout defaults to 0 so the group's reward variance
comes only from eviction sampling (clean advantage). Standalone; the main train script stays clean.

    uv run --no-sync python experiments/grpo_train.py --device cuda \
      --context-length 96 --needle-length 3 --chunk-size 8 --mem-chunks 6 --window-chunks 1 \
      --n-layers 4 --d-model 128 --epochs 40 --pg-warmup 8 --group-size 8 --sample-temp 1.0

    # sanity that trajectories diverge (no training):
    uv run --no-sync python experiments/grpo_train.py --divergence-check --group-size 8
"""

from __future__ import annotations

import argparse
import random
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from needle_task.config import DataConfig, add_data_extra_args, assoc_recall_kwargs, max_example_len, parse_range
from needle_task.data import CharTokenizer, NeedleDataset, collate_examples
from needle_task.mqar import atomic_mqar
from needle_task.ssa import build_ssa_model
from needle_task.train import model_config, num_parameters, save_checkpoint, wandb_context


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="copy"); p.add_argument("--haystack", default="filler")
    p.add_argument("--train-examples", type=int, default=2000)
    p.add_argument("--context-length", default="96"); p.add_argument("--num-needles", default="1")
    p.add_argument("--needle-length", default="3"); p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--payload-vocab-size", type=int, default=10); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-layers", type=int, default=4); p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4); p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.0)            # 0 -> group variance comes only from sampling
    p.add_argument("--rope-theta", type=float, default=10_000.0)
    p.add_argument("--chunk-size", type=int, default=8); p.add_argument("--mem-chunks", type=int, default=6)
    p.add_argument("--window-chunks", type=int, default=1); p.add_argument("--ste-temp", type=float, default=1.0)
    p.add_argument("--position-mode", choices=["original", "reindex"], default="original")
    p.add_argument("--epochs", type=int, default=40); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)         # max grad norm before opt.step; 0 disables
    p.add_argument("--device", default="auto"); p.add_argument("--locality-examples", type=int, default=64)
    p.add_argument("--samp-rollouts", type=int, default=4)         # sampled-policy locality: rollouts per example
    p.add_argument("--group-size", type=int, default=8)            # GRPO group size G
    p.add_argument("--sample-temp", type=float, default=1.0)       # eviction-sampling temperature
    p.add_argument("--pg-warmup", type=int, default=8)             # warmup epochs before the policy gradient
    p.add_argument("--oracle-warmup", action="store_true")         # force-keep the needle during warmup (train the read path)
    p.add_argument("--divergence-check", action="store_true")
    p.add_argument("--wandb", action="store_true"); p.add_argument("--wandb-project", default="ssa")
    p.add_argument("--wandb-entity"); p.add_argument("--wandb-name")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="offline")
    p.add_argument("--save-dir")                                   # save final model state_dict + args (off by default)
    add_data_extra_args(p)
    return p.parse_args()


def per_example_answer_loss(logits, ids, amask):                      # [B]
    m = amask[:, 1:]
    tok = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    return (tok * m).sum(1) / m.sum(1).clamp(min=1)


def oracle_keep_from_spans(spans_list, C, device):
    """Sequence-coordinate source spans -> chunk starts, padded with -1 to [B, K]."""
    per_ex = [sorted({((s + i) // C) * C for s, length in spans for i in range(length)})
              for spans in spans_list]
    width = max((len(s) for s in per_ex), default=1)
    out = torch.full((len(per_ex), max(width, 1)), -1, dtype=torch.long, device=device)
    for b, starts in enumerate(per_ex):
        if starts:
            out[b, :len(starts)] = torch.tensor(starts, device=device)
    return out


def make_loader(ds, pad_id, batch_size, shuffle, seed):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                      collate_fn=partial(collate_examples, pad_id=pad_id))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot_loss = tot_tok = correct = exact = count = nb = 0
    for batch in loader:
        ids = batch["input_ids"].to(device); amask = batch["answer_mask"].to(device)
        logits = model(ids)                                           # greedy (argmin) policy = deployed behavior
        per_ex = per_example_answer_loss(logits, ids, amask)
        preds, tgt, m = logits[:, :-1].argmax(-1), ids[:, 1:], amask[:, 1:]
        tot_loss += per_ex.mean().item(); tot_tok += m.sum().item()
        correct += ((preds == tgt) & m).sum().item()
        exact += sum(bool(torch.equal(preds[i][m[i]], tgt[i][m[i]])) for i in range(len(preds)))
        count += len(preds); nb += 1
    return {"loss": tot_loss / max(nb, 1), "token_acc": correct / max(tot_tok, 1), "exact": exact / max(count, 1)}


@torch.no_grad()
def evaluate_needle_locality(model, dataset, device, examples):
    """Bucket retained source objects and answer-token accuracy separately. In associative recall,
    retention covers the full key-value dictionary entry while accuracy maps only the source value
    to the generated answer, so key tokens are never compared with answer or EOS positions."""
    model.eval()
    C, w = model.cfg.chunk_size, model.cfg.window_chunks
    size = {"memory": 0, "window": 0, "lost": 0}
    answer_size = {"memory": 0, "window": 0, "lost": 0}
    hit = {"memory": 0, "window": 0, "lost": 0}; n = 0
    for i in range(min(examples, len(dataset))):
        item = dataset[i]
        ids = item["input_ids"].to(device)[None]
        logits, trace = model(ids, return_trace=True)                          # one pass: predictions + memory trace
        trace = trace[:, 0]                                                     # [n_chunks, M]
        a = item["answer_start"]
        kstar = min((a - 1) // C, trace.size(0) - 1)
        mem_starts = set(trace[kstar].tolist()) - {-1}
        preds = logits[0, :-1].argmax(-1)                                       # preds[t] predicts token t+1
        def bucket(start, k):
            j = (start + k) // C
            return "window" if j >= kstar - w else ("memory" if j * C in mem_starts else "lost")

        for start, length in item["needle_spans"]:
            for k in range(length):
                size[bucket(start, k)] += 1; n += 1
        off = 0
        for start, length in item["answer_spans"]:
            for k in range(length):
                b = bucket(start, k); answer_size[b] += 1
                ap = a + off + k
                if 0 < ap < ids.size(1):
                    hit[b] += int(preds[ap - 1].item() == ids[0, ap].item())
            off += length
    loc = {f"needle_{b}": size[b] / max(n, 1) for b in size}
    acc = {f"acc_{b}": hit[b] / max(answer_size[b], 1) for b in size}
    return {**loc, **acc}


@torch.no_grad()
def sampled_needle_locality(model, dataset, device, examples, rollouts):
    """Needle locality under the SAMPLED eviction policy (what training actually rolls out), averaged
    over `rollouts` samples per example. Moves as GRPO shifts the eviction distribution, BEFORE the
    greedy argmin (evaluate_needle_locality) flips -- a leading indicator that the policy is learning."""
    model.eval()
    C, w = model.cfg.chunk_size, model.cfg.window_chunks
    size = {"memory": 0, "window": 0, "lost": 0}; n = 0
    for i in range(min(examples, len(dataset))):
        item = dataset[i]
        ids = item["input_ids"].to(device)[None].repeat(rollouts, 1)           # `rollouts` sampled trajectories
        _, _, trace = model(ids, sample_evict=True, return_trace=True)         # trace [n_chunks, rollouts, M]
        a = item["answer_start"]; kstar = min((a - 1) // C, trace.size(0) - 1)
        for s in range(rollouts):
            mem_starts = set(trace[kstar, s].tolist()) - {-1}
            for start, length in item["needle_spans"]:
                for k in range(length):
                    j = (start + k) // C
                    b = "window" if j >= kstar - w else ("memory" if j * C in mem_starts else "lost")
                    size[b] += 1; n += 1
    return {f"samp_{b}": size[b] / max(n, 1) for b in size}


@torch.no_grad()
def divergence_check(model, dataset, device, G, C):
    """Tile one example G times under the sampling policy; do the trajectories diverge?"""
    model.eval()
    item = dataset[0]
    ids = item["input_ids"].to(device)[None].repeat(G, 1)             # G copies of one example
    _, _, trace = model(ids, sample_evict=True, return_trace=True)    # trace [n_chunks, G, M]
    kstar = min((item["answer_start"] - 1) // C, trace.size(0) - 1)
    kept = [tuple(sorted(set(trace[kstar, g].tolist()) - {-1})) for g in range(G)]
    needle_chunks = {(p // C) * C for s, l in item["needle_spans"] for p in range(s, s + l)}
    nim = [len(needle_chunks & (set(trace[kstar, g].tolist()) - {-1})) / max(len(needle_chunks), 1) for g in range(G)]
    distinct = len(set(kept))
    print(f"[divergence] G={G} sample_temp={model.sample_temp}: {distinct} distinct kept-sets / {G}")
    print(f"[divergence] needle-in-memory per replica: {[round(x, 2) for x in nim]}")
    print(f"[divergence] {'OK -> trajectories diverge (GRPO has signal)' if distinct > 1 else 'COLLAPSED -> raise --sample-temp'}")


def main():
    args = parse_args()
    cfg = DataConfig(task=args.task, haystack=args.haystack, train_examples=args.train_examples,
                     context_length=parse_range(args.context_length), num_needles=parse_range(args.num_needles),
                     needle_length=parse_range(args.needle_length), max_seq_len=args.max_seq_len,
                     payload_vocab_size=args.payload_vocab_size, seed=args.seed, **assoc_recall_kwargs(args))
    if max_example_len(cfg) > cfg.max_seq_len:
        raise ValueError(f"max example length {max_example_len(cfg)} exceeds max_seq_len {cfg.max_seq_len}")
    tok = CharTokenizer(cfg)
    if atomic_mqar(cfg):
        raise ValueError("Atomic MQAR uses the default experiments/token_train.py or needle_task.train; this GRPO trainer is legacy")
    datasets = {s: NeedleDataset(cfg, s, tok) for s in ("train", "val")}

    random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    mk = model_config(args, tok.vocab_size)
    model = build_ssa_model(pad_id=tok.pad_id, **mk).to(device)
    model.sample_temp = args.sample_temp
    C, G = model.cfg.chunk_size, args.group_size

    if args.divergence_check:
        divergence_check(model, datasets["val"], device, G, C)
        return

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = make_loader(datasets["train"], tok.pad_id, args.batch_size, True, args.seed)
    val_loader = make_loader(datasets["val"], tok.pad_id, args.batch_size, False, args.seed + 1)
    print(f"[grpo] device={device} params={num_parameters(model):,} C={C} M={model.cfg.mem_chunks} "
          f"w={model.cfg.window_chunks} G={G} sample_temp={args.sample_temp} pg_warmup={args.pg_warmup} "
          f"oracle_warmup={args.oracle_warmup} dropout={args.dropout}")

    with wandb_context(args, cfg, mk, num_parameters(model)) as run:
        if run is not None:
            run.define_metric("global_step"); run.define_metric("*", step_metric="global_step")
        step = 0
        for epoch in range(1, args.epochs + 1):
            pg_on = epoch > args.pg_warmup
            model.train()
            bar = tqdm(train_loader, desc=f"ep{epoch} {'pg' if pg_on else 'warmup'}", leave=False)
            for batch in bar:
                ids = batch["input_ids"].to(device); amask = batch["answer_mask"].to(device)
                if pg_on:
                    ids_g = ids.repeat_interleave(G, 0); amask_g = amask.repeat_interleave(G, 0)   # G samples / input
                    logits, evict_logp = model(ids_g, sample_evict=True)
                    per_ex = per_example_answer_loss(logits, ids_g, amask_g)        # [B*G]
                    R = (-per_ex).view(-1, G)                                        # rewards grouped [B, G]
                    adv = (R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-6)
                    pg = -(evict_logp.view(-1, G) * adv.detach()).mean()             # GRPO policy loss -> scorer
                    loss = per_ex.mean() + pg                                        # LM term -> backbone (via reads)
                else:
                    ok = oracle_keep_from_spans(batch["needle_spans"], C, device) if args.oracle_warmup else None
                    loss = per_example_answer_loss(model(ids, oracle_keep=ok), ids, amask).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step(); step += 1
                bar.set_postfix(loss=f"{loss.item():.3f}")
            val = evaluate(model, val_loader, device)
            loc = evaluate_needle_locality(model, datasets["val"], device, args.locality_examples)
            samp = sampled_needle_locality(model, datasets["val"], device, args.locality_examples, args.samp_rollouts)
            if run is not None:
                run.log({"global_step": step, "epoch": epoch, "val/loss": val["loss"], "val/token_acc": val["token_acc"],
                         "val/exact": val["exact"], "train/pg_on": float(pg_on),
                         **{f"val/{k}": v for k, v in loc.items()}, **{f"val/{k}": v for k, v in samp.items()}})
            print(f"epoch={epoch} pg={'on ' if pg_on else 'off'} val_loss={val['loss']:.4f} "
                  f"val_token_acc={val['token_acc']:.4f} val_exact={val['exact']:.4f} "
                  f"needle[mem/win/lost]={loc['needle_memory']:.2f}/{loc['needle_window']:.2f}/{loc['needle_lost']:.2f} "
                  f"acc[mem/win/lost]={loc['acc_memory']:.2f}/{loc['acc_window']:.2f}/{loc['acc_lost']:.2f} "
                  f"samp_mem={samp['samp_memory']:.2f}")

    save_checkpoint(model, args)


if __name__ == "__main__":
    main()
