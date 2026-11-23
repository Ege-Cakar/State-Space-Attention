"""Evaluation-only diagnostic: how much of SSA's language-modeling perplexity is paid per learned memory slot?
Convert k of the M memory slots into window chunks and read again.

The scorer runs unchanged (native M, w), giving each step's residents and their scores. At conversion count k,
query chunk t reads:
  * the window, enlarged to the w + k most recent chunks (t-w-k .. t-1);
  * of the native residents older than that window, the M - k with the highest current score. A resident's
    current score is its score in the latest decision (the one that produced step t's memory), so the residents
    left out are the ones the policy would evict next. Residents inside the enlarged window are already read.
Converted chunks are read exactly like window chunks: original RoPE position, no segment bias. They are stored
in the memory slots the left-out residents free; kept residents stay in their own slot with its segment bias.
k = 0 is the native read, k = M a sliding window over the w + M most recent chunks. A step never reads more
than M + w + 1 chunks; it reads fewer when more than k residents fall inside the enlarged window.
"""
from contextlib import contextmanager, nullcontext

import torch

from .. import ssa_parallel as sp
from .position_cap import ssa_memory_distance_cap
from .retention_probe import read_with


@contextmanager
def memory_seg_keep(keep):
    """Read memory with the segment bias only on slots where `keep` [B, T, M] is True, inside the block."""
    previous, sp.MEMORY_SEG_KEEP = sp.MEMORY_SEG_KEEP, keep
    try: yield
    finally: sp.MEMORY_SEG_KEEP = previous


def resident_scores(mem, scores):
    """Current score of every resident: [B, T, M], aligned with mem.residents. scores [B, E, M+1] are the
    decision-time slate scores. Steps before the first decision's result (t <= w + M) get 0; memory is not yet
    full there, so no resident has to be left out."""
    B, T, M = mem.residents.shape
    out = scores.new_zeros(B, T, M)
    if mem.E > 1: out[:, T - mem.E + 1:] = scores.gather(2, mem.keep)[:, :-1]   # decision e fills step w + M + e + 1
    return out


def converted_membership(mem, scores, k, cfg):
    """(membership read at conversion count k, kept [1, T, M]: slots that still hold a learned resident)."""
    M, w = cfg.mem_chunks, cfg.window_chunks
    res = mem.residents; B, T, _ = res.shape
    if B != 1 or not 0 <= k <= M or getattr(cfg, 'evict_delay', 0):
        raise ValueError('window conversion reads one sequence at a time, 0 <= k <= M, without eviction delay')
    step = torch.arange(T, device=res.device)[None, :, None]
    outside = mem.valid[None] & (res < step - w - k)                    # residents older than the enlarged window
    s = resident_scores(mem, scores.float()).masked_fill(~outside, float('-inf'))
    kept = outside & (s.argsort(dim=-1, descending=True, stable=True).argsort(dim=-1) < M - k)
    free = (~kept).long().cumsum(-1) - 1                                # index of each freed slot among the freed
    recent = step - w - 1 - free                                        # freed slot j reads the j-th chunk past the window
    new = torch.where(kept, res, torch.where((free < k) & (recent >= 0), recent, -1))
    return sp.Membership(new, new[0] >= 0, mem.cands, mem.keep, mem.decisions), kept


def read_converted(model, ids, mem, scores, k, cap=None):
    """An SSA LocalLM's logits at conversion count k, with memory keys optionally under a RoPE distance cap."""
    new, kept = converted_membership(mem, scores, k, model.reader.cfg)
    with memory_seg_keep(kept), (nullcontext() if cap is None else ssa_memory_distance_cap(cap)):
        return read_with(model, ids, new), kept
