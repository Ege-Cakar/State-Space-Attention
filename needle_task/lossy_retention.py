"""Lossy retention: how many attention hops separate the query from the needle under a membership.

Hop 0: a needle chunk is readable at the query step, as a memory resident or in the window.
Hop 1: a chunk readable at the query step was itself processed while a needle chunk was readable,
so its keys and values can carry the needle second-hand. Hop k: the same through k-1 intermediate
chunks. Edges are everything a chunk step could attend to: its memory residents plus the window
(the chunk itself and the window_chunks before it). Each example gets the minimum hop count to any
chunk of the queried statement, capped at max_hops (max_hops + 1 = beyond), plus answer exact, so
accuracy can be read per hop level.
"""
from __future__ import annotations

import torch

from .data import answer_targets, collate_examples, needle_queries


def readable(residents: torch.Tensor, valid: torch.Tensor, step: int, window: int) -> set[int]:
    """Chunk ids that chunk step `step` could attend to: valid residents plus the window."""
    chunks = set(residents[step][valid[step]].tolist())
    chunks.update(range(max(0, step - window), step + 1))
    return chunks


def hop_level(residents: torch.Tensor, valid: torch.Tensor, window: int, needle_chunks: set[int],
              query_step: int, max_hops: int) -> int:
    """Minimum hops from the query step to any needle chunk; max_hops + 1 when none is within max_hops."""
    frontier, seen = readable(residents, valid, query_step, window), set()
    for hops in range(max_hops + 1):
        if frontier & needle_chunks:
            return hops
        seen |= frontier
        frontier = set().union(*(readable(residents, valid, c, window) for c in frontier)) - seen
        if not frontier:
            break
    return max_hops + 1


def summarize(levels: list[int], exact: list[bool], max_hops: int) -> dict:
    n = max(len(levels), 1)
    out = {"examples": len(levels), "exact": sum(exact) / n}
    for k in range(max_hops + 2):
        rows = [e for l, e in zip(levels, exact) if l == k]
        name = f"hop{k}" if k <= max_hops else "beyond"
        out[f"frac_{name}"] = len(rows) / n
        out[f"acc_{name}"] = sum(rows) / len(rows) if rows else float("nan")
    lossy = [l for l in levels if l > 0]
    out["frac_retained"] = out["frac_hop0"]
    out["frac_reachable_lossy"] = sum(0 < l <= max_hops for l in levels) / n
    out["mean_hops_when_lost"] = sum(lossy) / len(lossy) if lossy else float("nan")
    return out


@torch.no_grad()
def needle_hops(model, dataset, device, examples: int, mask_fn, max_hops: int = 4, batch_size: int = 64,
                forward=None) -> dict:
    """Hop-level distribution and per-level whole-answer exact under `mask_fn(ids) -> Membership`."""
    from .ssa_parallel import forward_parallel
    forward = forward or (lambda ids, mem: forward_parallel(model, ids, mem))
    model.eval()
    C, w = model.cfg.chunk_size, model.cfg.window_chunks
    levels, exact = [], []
    total = min(examples, len(dataset))
    for start in range(0, total, batch_size):
        items = [dataset[i] for i in range(start, min(start + batch_size, total))]
        batch = collate_examples(items, pad_id=model.cfg.pad_id)
        ids = batch["input_ids"].to(device)
        targets = answer_targets(batch, ids)
        mem = mask_fn(ids)
        preds = forward(ids, mem)[:, :-1].argmax(-1)
        residents, valid = mem.residents.cpu(), mem.valid.cpu()
        T = residents.size(1)
        for i, item in enumerate(items):
            kstar = min((item["answer_start"] - 1) // C, T - 1)
            needle = {min((s + k) // C, T - 1) for _, s, n in needle_queries(item) for k in range(n)}
            levels.append(hop_level(residents[i], valid, w, needle, kstar, max_hops))
            positions = [p for p in item["answer_mask"].nonzero().flatten().tolist() if p > 0]
            exact.append(all(preds[i, p - 1].item() == targets[i, p].item() for p in positions))
    return summarize(levels, exact, max_hops)
