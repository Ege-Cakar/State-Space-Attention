"""Evaluation-only diagnostic: is the local window SSA needs a fixed number of tokens, or a share of what it reads?

The scorer is bypassed; only the trained reader weights are used. A layout is (M memory chunks, w window chunks):
each query chunk reads its own chunk, the w chunks before it, and M older chunks. Memory is filled by the real
lossy bookkeeping (ssa_parallel.replay) under a content-blind rule, so a chunk that is dropped never returns:
uniform random eviction ('random', which holds mostly recent chunks) or reservoir sampling ('reservoir', a
uniform sample of the whole past). The 'recency' rule (drop the oldest) turns the same budget into a sliding
window. Memory is read without segment bias at every layout: the reader has one bias per trained slot (34), and
the conversion probe measured that bias at under 0.03 perplexity on recent chunks.
"""
import copy
import dataclasses
from contextlib import nullcontext

import torch

from .. import ssa_parallel as sp
from .position_cap import ssa_memory_distance_cap


def reader_view(model, M, w):
    """The SSA LocalLM's reader with another memory layout and no segment bias; weights are shared, not copied."""
    view = copy.copy(model.reader)
    view.cfg = dataclasses.replace(model.reader.cfg, mem_chunks=M, window_chunks=w, seg_bias=False)
    return view


def membership(rule, T, cfg, device, seed):
    """One sequence's memory over T chunks (seeded). 'recency' drops the oldest. 'random' drops a uniformly drawn
    slate entry at every decision, so a chunk's stay is geometric with mean M + 1 steps: a soft recency window.
    'reservoir' is reservoir sampling: decision e (candidate = the (M + e + 1)-th eligible chunk) keeps the
    candidate with probability M / (M + e + 1) in place of a uniformly drawn resident, so memory is a uniform
    sample of every eligible chunk seen and most residents are old."""
    if rule == 'recency': return sp.replay(1, T, cfg, device, sp.decide_recency(cfg.chunk_size))
    if rule not in ('random', 'reservoir'): raise ValueError(f'Unknown memory rule {rule!r}')
    g = torch.Generator().manual_seed(seed); M = cfg.mem_chunks

    def decide(e, k, ids):                                # ids = residents ++ candidate; index M is the candidate
        j = torch.randint(M + 1 if rule == 'random' else M + e + 1, (1,), generator=g)
        return j.clamp(max=M).to(ids.device)
    return sp.replay(1, T, cfg, device, decide)


def read_layout(model, ids, M, w, rule, seed=0, cap=None):
    """Logits for one sequence under layout (M, w) and a memory rule, optionally with capped memory distances."""
    view = reader_view(model, M, w); T = sp.n_chunks(ids.size(1), view.cfg.chunk_size)
    mem = membership(rule, T, view.cfg, ids.device, seed)
    with nullcontext() if cap is None else ssa_memory_distance_cap(cap):
        return sp.forward_parallel(view, ids, mem, use_flex=False,     # one read path for capped and uncapped
                                   embeddings=sp.frozen_features(view, ids, 'tokens').flatten(1, 2))
