"""speedbench — measured training-step cost of SSA vs the base transformer across sizes and contexts.

WHAT IT MEASURES. One full production training step per cell — forward (for SSA: the frozen-feature
scorer sweep + the fused centered-STE attention, i.e. experiments/token_train.token_step verbatim),
loss, backward, AdamW step — on synthetic batches. Reported per cell: wall time per step, time per
1000 tokens, peak allocated CUDA memory, and the batch size that fit. Warmup steps are excluded.

PROTOCOL CHOICES (fixed, so the fits are clean; every one is recorded in the output):
  * recovery OFF and heads OFF: their cost is task-dependent (trigger volume), not a scaling
    property of the architecture; real-suite epoch times already price them.
  * scorer fixed at 2 layers x 160 dims at EVERY size (~0.9M params): the deployment intent is a
    small constant-cost selector, not one that grows with the backbone.
  * gradient checkpointing ON for both architectures at every cell — the production setting for
    the large lines, applied uniformly so cross-size fits compare like with like.
  * the SSA sweep runs EAGER (no CUDA-graph capture), so SSA times are conservative: production
    has a captured-graph fast path for the launch-bound sweep.
  * fp32, AdamW, vocab 64, dropout 0. M=16, C=8, w=1 fixed across contexts — the point being
    measured is a fixed state against growing context.

Usage (one size per GPU):
    uv run --no-sync python experiments/diagnostics/speedbench.py --size 25M --device cuda
    uv run --no-sync python experiments/diagnostics/speedbench.py --size L3M --device cpu \
        --contexts 512 --steps 2 --batches 2          # CPU smoke
Fit + figure afterwards: experiments/diagnostics/speedbench_fit.py speedbench_out/*.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# name -> (n_layers, d_model, n_heads, d_ff); head dim 64, d_ff ~ (8/3)d rounded to 16.
# params ~ 12 L d^2: 3.1M / 25M / 85M / 314M / 1.11B.
SIZES = {
    "L3M":  (4, 256, 4, 688),
    "25M":  (8, 512, 8, 1376),
    "85M":  (12, 768, 12, 2048),
    "314M": (16, 1280, 20, 3416),
    "1B":   (22, 2048, 32, 5456),
}
CONTEXTS = (512, 1024, 2048, 4096, 8192, 10240)
VOCAB, PAD = 64, 0


def build_ssa(nl, d, nh, dff, ctx, device):
    from needle_task.ssa import build_ssa_model
    from needle_task.ssa_parallel import TokenScorer
    model = build_ssa_model(vocab_size=VOCAB, pad_id=PAD, max_seq_len=ctx, n_layers=nl,
                            d_model=d, n_heads=nh, d_ff=dff, dropout=0.0, chunk_size=8,
                            mem_chunks=16, window_chunks=1, ste_temp=1.0).to(device)
    model.scorer = torch.nn.Identity()                 # external token head, as in token_train
    scorer = TokenScorer(model.cfg, dim=160, layers=2).to(device)
    return model, scorer


def build_tx(nl, d, nh, dff, ctx, device):
    from needle_task.model import build_model
    return build_model(vocab_size=VOCAB, pad_id=PAD, max_seq_len=ctx, n_layers=nl,
                       d_model=d, n_heads=nh, d_ff=dff, dropout=0.0).to(device), None


def one_step(arch, model, scorer, opt, ids):
    from token_train import token_step
    opt.zero_grad(set_to_none=True)
    if arch == "ssa":
        logits, mem, _, _ = token_step(model, scorer, ids, grad_checkpoint=True,
                                       ste_centered=True)
    else:
        logits = model(ids, grad_checkpoint=True)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
    loss.backward()
    opt.step()
    return loss


def bench_cell(arch, size_name, ctx, device, steps, warmup, batches):
    nl, d, nh, dff = SIZES[size_name]
    build = build_ssa if arch == "ssa" else build_tx
    for B in batches:
        model = scorer = opt = None
        try:
            torch.manual_seed(0)
            model, scorer = build(nl, d, nh, dff, ctx, device)
            params = list(model.parameters()) + (list(scorer.parameters()) if scorer else [])
            n_params = sum(p.numel() for p in params)
            opt = torch.optim.AdamW(params, lr=1e-4)
            ids = torch.randint(1, VOCAB, (B, ctx), device=device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
            for _ in range(warmup):
                one_step(arch, model, scorer, opt, ids)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                one_step(arch, model, scorer, opt, ids)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / steps
            peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
            return dict(arch=arch, size=size_name, params=n_params, ctx=ctx, batch=B,
                        s_per_step=round(dt, 4), ms_per_ktok=round(dt / (B * ctx) * 1e6, 3),
                        peak_gib=round(peak, 3) if peak is not None else None,
                        grad_ckpt=True, sweep="eager", oom=False)
        except torch.cuda.OutOfMemoryError:
            del model, scorer, opt
            torch.cuda.empty_cache()
            continue
    return dict(arch=arch, size=size_name, ctx=ctx, oom=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", required=True, choices=list(SIZES))
    p.add_argument("--contexts", type=int, nargs="*", default=list(CONTEXTS))
    p.add_argument("--archs", nargs="*", default=["ssa", "tx"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--batches", type=int, nargs="*", default=[16, 8, 4, 2, 1])
    p.add_argument("--out", default="speedbench_out")
    args = p.parse_args()
    device = torch.device(args.device)
    rows = []
    for ctx in args.contexts:
        for arch in args.archs:
            r = bench_cell(arch, args.size, ctx, device, args.steps, args.warmup, args.batches)
            rows.append(r)
            print(json.dumps(r), flush=True)
    out = Path(__file__).resolve().parents[2] / args.out
    out.mkdir(exist_ok=True)
    (out / f"speedbench_{args.size}.json").write_text(json.dumps(rows, indent=1))
    print(f"wrote {out}/speedbench_{args.size}.json ({len(rows)} cells)")


if __name__ == "__main__":
    main()
