"""Parallel SSA training via hard Jacobi mask iteration.

Given the per-eviction-step memory membership (the "mask"), SSA's chunk-recurrent
forward collapses to a block-sparse parallel pass: every chunk's key set is fixed,
and chunk hiddens depend only on earlier mask rows (triangular). The sequential
trajectory is the unique fixed point of that system; `solve_mask` recovers it by
Jacobi sweeps (parallel forward -> decision resweep on frozen hiddens), exact in
<= E sweeps with prefix-exactness growing >= 1 decision per sweep. `training_pass`
reproduces the sequential gradients under a fixed mask — including the STE weight
path and the scorer-input coupling — via two forwards with identical values
(node duplication; gradients add by chain-rule linearity).

The Jacobi machinery (replay/forward_parallel/sweep_decisions/solve_mask/training_pass)
operates on an existing `SSAModel`'s modules with no new parameters and is certified
sequential-equivalent by test_ssa_parallel.py. The Route B block below (LocalScorer,
decide_frozen, frozen_features, frozen_ste_w) is a DIFFERENT architecture — frozen
per-chunk scores, prefix-top-M membership, its own parameters — with no sequential
counterpart and no equivalence claim; its ste_w is a surrogate objective by design.
Sequential equivalence and Jacobi training require dropout zero. Nonzero reader dropout
is supported by the default semi-parallel constructor and its token trainer.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention as _flex_attention

from .ssa import RMSNorm, ScorerMHA, SSAModel, SwiGLU, apply_rope, rope_tables

_compiled_flex_attention = torch.compile(_flex_attention, fullgraph=True, dynamic=True)
_compiled_create_block_mask = torch.compile(create_block_mask, fullgraph=True, dynamic=True)
# dynamic=True is load-bearing: recovery reruns tile candidates into near-arbitrary batch
# sizes and decode grows the length token by token — static shapes recompile per shape until
# the dynamo cache overflows, and fullgraph turns that into FailOnRecompileLimitHit mid-run.
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
# ^ flex recompiles per (B, L) shape: curriculum stages x train/val/locality/recovery-tile
#   batch sizes exceed dynamo's default 8-entry cache

FLEX_ENABLED = True   # kill switch (--no-flex in the trainers/bench): some torch builds fail to
                      # compile the flex kernel; the gather+SDPA fallback is exact and tested

# fp32 tiles: the default 128x128 forward tile wants ~113KB shared memory per SM, over the
# RTX PRO 6000 (Blackwell) limit of ~99KB (fine on H100/H200's 227KB) — Triton then finds
# "no valid configs" at the first multi-block sequence length. 64x64 quarters the footprint,
# and num_stages=1 stops software pipelining from re-multiplying the K/V buffers past it.
_FLEX_TILES = {"BLOCK_M": 64, "BLOCK_N": 64,
               "BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32,
               "num_stages": 1,
               # torch 2.7 routes queries shorter than 128 tokens (curriculum stage 0) to its flex
               # DECODING kernel, whose `seq_len_q <= BLOCK_M` guard cannot be proven under
               # dynamic=True and aborts lowering. Same attention, main kernel.
               "FORCE_USE_FLEX_ATTENTION": True}


@contextmanager
def reader_eval(model):
    """Dropout-free reader measurement, preserving grad mode and every module's mode.

    Zero-dropout models take the historical path without toggling module flags.
    The separately registered token scorer is unaffected.
    """
    if not getattr(model.cfg, "dropout", 0.0):
        yield
        return
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training


@dataclass
class Membership:
    """Replay of the eviction bookkeeping for a fixed decision sequence.

    Decision step e happens at the end of chunk step k_e = w + M + e (candidate =
    chunk M + e); chunk step k reads `residents[:, k]` (state before step k's
    admission) with `valid[k]` marking filled slots. Slot order matches ssa.py's
    compaction (`_gather1(cat, keep)`) exactly, so seg-embedding indices and STE
    slot alignment carry over.
    """

    residents: torch.Tensor  # [B, T, M] chunk ids in slot order, -1 = empty
    valid: torch.Tensor      # [T, M] bool (fill count is batch-uniform)
    cands: torch.Tensor      # [B, E, M+1] chunk ids scored at step e (residents ++ candidate)
    keep: torch.Tensor       # [B, E, M] kept indices into the M+1, ascending
    decisions: torch.Tensor  # [B, E] dropped chunk id per step

    @property
    def E(self) -> int:
        return self.decisions.size(1)

    def to(self, device) -> "Membership":
        return Membership(*(t.to(device) for t in
                            (self.residents, self.valid, self.cands, self.keep, self.decisions)))

    def rows(self, idx) -> "Membership":
        return Membership(self.residents[idx], self.valid, self.cands[idx], self.keep[idx], self.decisions[idx])


def cat_memberships(mems: list[Membership]) -> Membership:
    return Membership(torch.cat([m.residents for m in mems]), mems[0].valid,
                      torch.cat([m.cands for m in mems]), torch.cat([m.keep for m in mems]),
                      torch.cat([m.decisions for m in mems]))


def n_chunks(L: int, C: int) -> int:
    return (L + C - 1) // C


def live_mem(cfg) -> int:
    """Scored (live) memory capacity: M minus the eviction delay's readable tail. Every slate,
    keep map, and decision-to-step constant runs at this width; cfg.mem_chunks stays the READ
    width (residents/valid/ste weights [.., M]) so the budget the compression claim quotes is
    unchanged."""
    return cfg.mem_chunks - getattr(cfg, "evict_delay", 0)


def replay(B: int, T: int, cfg, device, decide) -> Membership:
    """Run the admission/eviction bookkeeping with `decide(e, k, full_ids) -> drop_idx [B]`,
    where full_ids [B, Ml+1] lists the current residents (slot order) ++ candidate.
    cfg.evict_delay = K > 0 (--evict-delay, after DMS delayed eviction,
    arXiv:2506.05345): live capacity shrinks to Ml = M - K, and a chunk dropped at step k stays
    READABLE at steps k+1 .. k+K (residents slots Ml..M-1, newest first) before it is deleted.
    Decisions are irrevocable, dropped chunks never re-enter the slate, and total readable
    stays <= M — the honest budget. Pure gathers, so CUDA-graph capture is unaffected."""
    M, w, K = cfg.mem_chunks, cfg.window_chunks, getattr(cfg, "evict_delay", 0)
    Ml = M - K
    E = max(T - w - Ml, 0)
    order = torch.full((B, Ml), -1, dtype=torch.long, device=device)
    residents = torch.full((B, T, M), -1, dtype=torch.long, device=device)
    cands = torch.full((B, E, Ml + 1), -1, dtype=torch.long, device=device)
    keep = torch.zeros(B, E, Ml, dtype=torch.long, device=device)
    decisions = torch.full((B, E), -1, dtype=torch.long, device=device)
    base_idx = torch.arange(Ml, device=device).expand(B, Ml)
    n, e = 0, 0
    for k in range(T):
        residents[:, k, :Ml] = order
        if k >= w:                                        # chunk k-w exits the window
            if n < Ml:
                order = order.clone(); order[:, n] = k - w; n += 1
            else:
                full_ids = torch.cat([order, torch.full((B, 1), k - w, dtype=torch.long, device=device)], 1)
                drop = decide(e, k, full_ids)
                # indices 0..M excluding drop, ascending: j + (j >= drop). The old boolean-mask
                # indexing hid a nonzero() -> device-to-host sync per step — E hidden syncs per
                # sweep in eager mode, and illegal under CUDA-graph stream capture.
                kp = base_idx + (base_idx >= drop[:, None]).long()
                cands[:, e], keep[:, e] = full_ids, kp
                decisions[:, e] = full_ids.gather(1, drop[:, None]).squeeze(1)
                order = full_ids.gather(1, kp)
                e += 1
    mem_n = (torch.arange(T, device=device) - w).clamp(0, Ml)
    valid = torch.arange(Ml, device=device)[None] < mem_n[:, None]                # [T, Ml]
    if K:
        # decision e fires at chunk step k_e = w + Ml + e, so tail slot j at step k holds the
        # chunk dropped by decision e = k - 1 - j - (w + Ml), while 0 <= e < E.
        e_idx = (torch.arange(T, device=device)[:, None] - 1 - (w + Ml)
                 - torch.arange(K, device=device)[None])                          # [T, K]
        ok = (e_idx >= 0) & (e_idx < E)
        if E:
            residents[:, :, Ml:] = torch.where(ok[None], decisions[:, e_idx.clamp(0, E - 1)],
                                               torch.full_like(e_idx, -1)[None])
        valid = torch.cat([valid, ok], 1)
    return Membership(residents, valid, cands, keep, decisions)


class SweepGraph:
    """One CUDA-graph capture of a full `sweep_decisions` call at a fixed feats shape: the
    sweep's ~35 kernels x E steps collapse into a single graph replay. Capture is sound
    because the sweep branches only on python loop counters (never tensor values) and routes
    all data-dependence through device-side gathers — the recorded kernel sequence IS the
    computation. Scorer weights are read by pointer at replay, so in-place optimizer updates
    are seen automatically; outputs are cloned out of the graph's private pool each run."""

    def __init__(self, scorer, feats, T: int, cfg):
        self.inp = feats.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):                         # allocator/cuBLAS warmup pass
            sweep_decisions(scorer, self.inp, T, cfg)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = sweep_decisions(scorer, self.inp, T, cfg)

    def run(self, feats) -> "Membership":
        self.inp.copy_(feats)
        self.graph.replay()
        o = self.out
        return Membership(o.residents.clone(), o.valid.clone(), o.cands.clone(),
                          o.keep.clone(), o.decisions.clone())


GRAPH_CACHE_CAP = 16      # ranged task knobs pad each batch to ITS OWN max, so one stage can
                          # produce a dozen shapes, each pinning a private graph pool plus an
                          # input clone (~30-200 MB at L sizes). Oldest-first
                          # eviction: early-stage shapes stop recurring once the stage advances.


def sweep_decisions_graphed(scorer, feats, T: int, cfg, cache: dict) -> "Membership":
    """`sweep_decisions` through a per-shape CUDA-graph cache, bounded at GRAPH_CACHE_CAP
    entries (shapes recur within a stage; evicted shapes just re-capture). A build/runtime
    that cannot capture warns once and pins that shape to the eager sweep."""
    key = (tuple(feats.shape), feats.dtype)
    if key not in cache:
        if len(cache) >= GRAPH_CACHE_CAP:
            cache.pop(next(iter(cache)))                      # dicts are insertion-ordered
        try:
            cache[key] = SweepGraph(scorer, feats, T, cfg)
        except RuntimeError as e:
            print(f"[cuda-graphs] capture failed for shape {key} ({e}); using eager sweeps")
            cache[key] = None
    g = cache[key]
    return g.run(feats) if g is not None else sweep_decisions(scorer, feats, T, cfg)


_GEOM_CACHE: dict = {}


def _geometry(cfg, T: int, Dh: int, dt, dev):
    """Membership-INDEPENDENT per-shape constants (rope tables, causal/window masks), built once
    per (shape, dtype, device): the counterfactual tiles and the decode loop call forward_parallel
    hundreds of times at a handful of shapes, and this chain is ~10 launches per call. key_valid
    stays per-call — it reads mem.valid, which empty_membership sets differently."""
    C, M, w = cfg.chunk_size, cfg.mem_chunks, cfg.window_chunks
    key = (T, C, M, w, Dh, cfg.rope_theta, cfg.position_mode, dt, dev)
    if key not in _GEOM_CACHE:
        own_cos, own_sin = rope_tables(torch.arange(T * C, device=dev).view(T, C), Dh, cfg.rope_theta, dt)
        mem_cos = mem_sin = None
        if cfg.position_mode == "reindex":                     # compact slots just before the window
            win_start = (torch.arange(T, device=dev) - torch.arange(T, device=dev).clamp(max=w)) * C
            starts = win_start[:, None] - (M - torch.arange(M, device=dev))[None] * C
            mem_cos, mem_sin = rope_tables(starts[..., None] + torch.arange(C, device=dev),
                                           Dh, cfg.rope_theta, dt)                   # [T,M,C,Dh]
        causal = torch.triu(torch.ones(C, C, dtype=torch.bool, device=dev), 1)
        win_valid = (torch.arange(T, device=dev)[:, None] - w + torch.arange(w, device=dev)[None]) >= 0
        _GEOM_CACHE[key] = (own_cos, own_sin, mem_cos, mem_sin, causal, win_valid)
    return _GEOM_CACHE[key]


def decide_from(decisions: torch.Tensor):
    """Replay recorded decisions (dropped chunk ids [B, E])."""
    return lambda e, k, full_ids: (full_ids == decisions[:, e, None]).long().argmax(1)


def decide_from_or_recency(decisions: torch.Tensor, C: int):
    """`decide_from` with an EXPLICIT fallback: when the recorded chunk is absent from this
    step's rebuilt residents (an earlier decision changed the trajectory — possible only in
    the not-yet-exact suffix of a Jacobi resweep), drop the oldest chunk instead of
    decide_from's silent slot 0."""
    def decide(e, k, full_ids):
        hit = full_ids == decisions[:, e, None]
        return torch.where(hit.any(1), hit.long().argmax(1), (full_ids * C).argmin(1))
    return decide


def decide_recency(C: int):
    """Drop the oldest chunk — ssa.py's `evict_mode="recency"` rule; the iteration init."""
    return lambda e, k, full_ids: (full_ids * C).argmin(1)


def decide_recency_keep0(C: int):
    """Drop-oldest that never evicts chunk 0. The multi-task hop count is WRITTEN in chunk 0 and
    plain drop-oldest loses it on its very first decision — this control prices that one token
    (khopserve 1E, 2026-08-23)."""
    return lambda e, k, full_ids: full_ids.masked_fill(full_ids == 0, 1 << 30).argmin(1)


def decide_random(seed_stream: bool = True):
    """Uniform eviction over the slate — the FLOOR control (measure
    against random-chance eviction). Uses the global (seeded) RNG like sampled eviction, so a
    run's recorded decisions replay exactly downstream; propensity is the known constant
    1/|slate|, so no logging is needed for inverse-propensity work."""
    return lambda e, k, full_ids: torch.randint(full_ids.size(1), (full_ids.size(0),),
                                                device=full_ids.device)


def decide_oracle(oracle_keep: torch.Tensor, C: int):
    """ssa.py's oracle branch: drop the lowest slot index whose chunk start is not protected.
    `oracle_keep` [B, K] token chunk-starts, -1 padded (see grpo_train.oracle_keep_from_spans)."""
    def decide(e, k, full_ids):
        prot = ((full_ids * C)[:, :, None] == oracle_keep[:, None, :]).any(-1)
        idx = torch.arange(full_ids.size(1), device=full_ids.device).expand_as(full_ids)
        return idx.float().masked_fill(prot, float("inf")).argmin(1)
    return decide


ATTN_CAPTURE: list | None = None   # diag probes: when a list, the gather path appends
                                   # (t0, softmax probs [B,nt,H,C,Nk]) per layer call
MEMORY_DISTANCE_CAP: int | None = None  # evaluation-only diagnostic (slm/position_cap.py): when set,
                                         # memory keys are read at most this many tokens before the query chunk
MEMORY_SEG_KEEP: torch.Tensor | None = None  # evaluation-only diagnostic (slm/window_conversion.py): [B, T, M] bool;
                                             # when set, memory slots marked False are read without the segment bias
SCORE_NORM_SIGMA = (0.05, 20.0)   # clamp on the per-slate rms: floor stops near-tie noise
                                  # amplification, ceiling retains a residue of scale signal


def standardize_scores(s: torch.Tensor) -> torch.Tensor:
    """s~ = (s - mean) / clamp(rms(s - mean), lo, hi), stats DETACHED per slate (last dim).
    Order-preserving -> the hard argmin policy is unchanged; what changes is the EFFECTIVE
    TEMPERATURE of every softmax consumer (drop softmax saturates as ||s|| grows even when
    no decision flips — the failure the new scorer telemetry measures) and the units of the
    pairwise credit margins. Stop-grad stats: the numerator keeps full gradient; scale is
    removed as a degree of freedom the losses can drift along, not trained toward a target."""
    d = s.detach()
    mu = d.mean(-1, keepdim=True)
    return (s - mu) / (d - mu).square().mean(-1, keepdim=True).sqrt().clamp(*SCORE_NORM_SIGMA)


def sweep_decisions(scorer, feats: torch.Tensor, T: int, cfg, protect: torch.Tensor | None = None,
                    sample_temp: float = 0.0) -> Membership:
    """One Gauss-Seidel decision sweep on frozen per-chunk features [B, T, C, d]: replay the
    bookkeeping, calling `scorer` (argmin drop, as sequential) at every decision step.
    feats = backbone hiddens (hidden-level arm) or raw token embeddings (token-level arm).
    `protect` [B]: a chunk id per row that is never chosen for eviction (rescoring
    counterfactuals: 'keep c and let the policy act with c present').
    cfg.score_ema > 0: evict on an EMA of scores over eviction rounds — survivors carry their
    smoothed value (reindexed with the same keep mapping), the candidate enters raw, and the
    first decision's residents start at their raw scores. Pure decision-side state (detached,
    elementwise + gather only), so it is CUDA-graph capturable; STE/credit gradients stay on
    raw scores via batched_scorer. `protect` masks the smoothed copy only — inf never enters
    the carried state.
    cfg.score_norm (--score-norm): standardize each step's slate at PRODUCTION, before the EMA
    state and before argmin/Boltzmann sampling. argmin is invariant (order-preserving), so the
    greedy policy is untouched; the SAMPLED policy intentionally becomes scale-free. Elementwise
    math plus one reduction, so CUDA-graph capture (SweepGraph) is unaffected."""
    w, beta = cfg.window_chunks, getattr(cfg, "score_ema", 0.0)
    norm = getattr(cfg, "score_norm", False)
    b = torch.arange(feats.size(0), device=feats.device)[:, None]
    base_m = torch.arange(live_mem(cfg), device=feats.device)[None]
    state = [None]                                            # [B, Ml] smoothed resident scores

    use_pos = getattr(scorer, "posf", None) is not None       # --scorer-pos-feats: slate positions
    mode = getattr(scorer, "mode", "rescore")
    if mode != "rescore" and (beta or norm):
        raise ValueError("score modes 'entry'/'chunk' exclude score EMA and score normalization")
    table = None if mode == "rescore" else entry_table(scorer, feats, cfg)   # lifelong entry scores

    def decide(e, k, full_ids):
        if table is not None:                                 # 'entry' scores ONLY the candidate, in the
            if mode == "entry":                               # full slate context; residents keep theirs
                table[:, k - w] = scorer(feats[b, full_ids[:, :-1]], feats[:, k - w][:, None],
                                         feats[:, k - w + 1: k + 1])[:, -1]
            scores = table.gather(1, full_ids)
        else:
            kw = {"slate_pos": full_ids.float() / 1024.0} if use_pos else {}
            scores = scorer(feats[b, full_ids[:, :-1]], feats[:, k - w][:, None], feats[:, k - w + 1: k + 1], **kw)
        if norm:
            scores = standardize_scores(scores)
        if beta:
            prev = scores[:, :-1].detach() if e == 0 else state[0]
            sm = torch.cat([beta * prev + (1 - beta) * scores[:, :-1].detach(), scores[:, -1:].detach()], 1)
        else:
            sm = scores
        dec = sm if protect is None else sm.masked_fill(full_ids == protect[:, None], float("inf"))
        if sample_temp > 0:
            # Stochastic eviction: TRAINING-only exploration in
            # policy space — sample the drop from the same softmax the STE differentiates,
            # so "kept c*" states arise on-policy and the reader trains on them natively.
            # Deployment/eval stay argmin (temp 0). +inf-protected rows get probability 0.
            # Uses the global (seeded) RNG; recorded decisions replay exactly downstream.
            drop = torch.multinomial(torch.softmax(-dec.detach() / sample_temp, dim=1), 1).squeeze(1)
        else:
            drop = dec.argmin(1)
        if beta:
            kp = base_m + (base_m >= drop[:, None]).long()
            state[0] = sm.gather(1, kp)
        return drop

    return replay(feats.size(0), T, cfg, feats.device, decide)


def forward_parallel(model: SSAModel, input_ids: torch.Tensor, mem: Membership, *,
                     ste_w: torch.Tensor | None = None, ste_centered: bool = False,
                     return_h: bool = False, need_logits: bool = True,
                     grad_checkpoint: bool = False, use_flex: bool | None = None,
                     embeddings: torch.Tensor | None = None, max_query_batch_steps: int = 2048):
    """All-chunks-at-once read under fixed membership; sequential equivalence requires dropout 0.
    `ste_w` [B, T, M]: post-softmax memory read weights (forward values must be 1).
    In original-position CUDA runs, flex attention serves BOTH the plain and the STE forward:
    the STE rides a two-call logsumexp identity (see layer()) instead of materializing the
    attention matrix, so the read-weight gradient keeps fused speed and memory. The gather path
    remains for reindex positions and non-CUDA verification.
    `ste_centered` (--ste-centered): the ADVANTAGE form — the weighted read is RENORMALIZED
    (softmax(s + log w)V), so d ste_w = P(g.v - g.out), a chunk's contribution above its share
    of the read's average, instead of the exact form's raw P(g.v). Forward still == plain
    attention at w == 1, and the fused path needs ONE flex call instead of two. Gather
    attention processes at most `max_query_batch_steps` B*query-chunk instances at once; every
    query retains its complete key set and softmax. `use_flex=True/False` forces a path for
    equivalence benchmarks; None selects it when eligible. Training with reader dropout uses
    gather attention because FlexAttention has no probability-dropout argument. Dropout is
    applied after STE weighting/normalization; it is never renormalized. Positive-dropout RNG
    depends on query tiling. Evaluation and zero-dropout execution keep their usual backends."""
    cfg = model.cfg
    dropout_p = cfg.dropout if model.training else 0.0
    B, L = input_ids.shape
    C, H, M, w = cfg.chunk_size, cfg.n_heads, cfg.mem_chunks, cfg.window_chunks
    Dh, dev = cfg.d_model // H, input_ids.device
    ids = F.pad(input_ids, (0, (-L) % C), value=cfg.pad_id) if L % C else input_ids
    T = ids.size(1) // C
    if max_query_batch_steps < 1:
        raise ValueError("max_query_batch_steps must be positive")
    x = model.tok(ids) if embeddings is None else embeddings              # [B, Lp, d]
    if x.shape != (B, T * C, cfg.d_model):
        raise ValueError(f"embeddings shape {tuple(x.shape)} != {(B, T * C, cfg.d_model)}")
    x = model.drop(x)
    dt = x.dtype
    if use_flex is True and dropout_p:
        raise ValueError("flex attention does not support training with attention dropout")
    flex_math = cfg.position_mode == "original" and FLEX_ENABLED and not dropout_p
    flex_ok = flex_math and (dev.type == "cuda" or
                             (use_flex is True and dev.type == "cpu" and not torch.is_grad_enabled()))
    if use_flex is True and not flex_ok:
        raise ValueError("flex attention needs original positions; backward needs CUDA")
    use_flex = flex_ok if use_flex is None else use_flex
    cap = MEMORY_DISTANCE_CAP
    if cap is not None:
        if model.training or torch.is_grad_enabled() or cap % C or cap < (w + 1) * C:
            raise ValueError("the memory distance cap is evaluation-only and a chunk multiple beyond the window")
        use_flex = False                                  # the gather path ropes memory keys per query chunk
    seg_keep = MEMORY_SEG_KEEP
    if seg_keep is not None:
        if model.training or torch.is_grad_enabled() or seg_keep.shape != (B, T, M):
            raise ValueError("the segment-bias mask is evaluation-only and shaped [B, T, M]")
        use_flex = False                                  # the gather path adds the segment bias per slot

    # own_cos/own_sin [T, C, Dh]; mem_cos/mem_sin [T, M, C, Dh] (reindex only). original mode:
    # memory keys are roped at their SOURCE positions, so gather-then-rope == rope-then-gather —
    # reuse ks_own and skip the whole memory-branch rope chain (its saved intermediates were
    # ~20% of per-layer activation memory).
    own_cos, own_sin, mem_cos, mem_sin, causal, win_valid = _geometry(cfg, T, Dh, dt, dev)
    seg = model.seg.view(1, 1, M, H, 1, Dh) if getattr(cfg, "seg_bias", True) else None

    b_idx = torch.arange(B, device=dev)[:, None, None]
    mem_idx = mem.residents.clamp(min=0)                                  # [B, T, M]
    key_valid = torch.cat([mem.valid[:, :, None].expand(T, M, C).reshape(T, M * C),
                           win_valid[:, :, None].expand(T, w, C).reshape(T, w * C),
                           torch.ones(T, C, dtype=torch.bool, device=dev)], 1)                        # [T, Nk]
    sdpa_mask = None
    block_mask = slot_of = None
    if use_flex:
        slot_of = torch.full((B, T, T), -1, dtype=torch.long, device=dev)   # (q chunk, k chunk) -> slot
        live = mem.valid[None].expand(B, -1, -1) & mem.residents.ge(0)
        bl, qchunk, slot = torch.where(live)
        slot_of[bl, qchunk, mem.residents[bl, qchunk, slot]] = slot

        def mask_mod(b, h, qi, ki):                           # pure loads + scalar arithmetic ONLY:
            qc, kc = qi // C, ki // C                         # inductor cannot lower a .any() reduction
            return ((slot_of[b, qc, kc] >= 0) | ((kc < qc) & (kc >= qc - w))
                    | ((kc == qc) & (ki <= qi)))

        make_mask = _compiled_create_block_mask if dev.type == "cuda" else create_block_mask
        block_mask = make_mask(mask_mod, B, None, T * C, T * C, device=dev, BLOCK_SIZE=128)
    elif ste_w is None:                                       # gather-SDPA fallback
        sdpa_mask = key_valid[:, None, None, :].expand(T, 1, C, key_valid.size(1)).clone()  # True = attend
        sdpa_mask[..., -C:] &= ~causal

    def layer(x, blk):
        y = blk.n1(x)
        q, ks, vs = blk.attn.qkv(y).view(B, T, C, 3, H, Dh).permute(3, 0, 1, 4, 2, 5)  # [B, T, H, C, Dh]
        ks, vs = blk.attn.storage(ks, vs)                      # K/V storage precision (cfg.kv_dtype)
        qr = apply_rope(q, own_cos[None, :, None], own_sin[None, :, None])
        ks_own = apply_rope(ks, own_cos[None, :, None], own_sin[None, :, None])

        if use_flex:
            flat = lambda z: z.permute(0, 2, 1, 3, 4).reshape(B, H, T * C, Dh)
            qf, kf, vf = flat(qr), flat(ks_own), flat(vs)
            qseg = (torch.einsum("bhld,mhd->bhlm", qf, model.seg.view(M, H, Dh)) / Dh ** 0.5) \
                if seg is not None else None

            def mk_mod(u):                        # u [B, T, M]: log read-weights on memory slots
                def score_mod(score, b, h, qi, ki):
                    slot = slot_of[b, qi // C, ki // C]
                    sc = slot.clamp(min=0)
                    if qseg is not None:
                        bias = qseg[b, h, qi, sc]
                        if u is not None:
                            bias = bias + u[b, qi // C, sc]
                    elif u is not None:
                        bias = u[b, qi // C, sc]
                    else:
                        return score
                    return torch.where(slot >= 0, score + bias, score)
                return score_mod

            attend = _compiled_flex_attention if dev.type == "cuda" else _flex_attention
            kw = dict(block_mask=block_mask,
                      kernel_options=_FLEX_TILES if dev.type == "cuda" else None)
            if ste_w is None:
                o = attend(qf, kf, vf, score_mod=mk_mod(None), **kw)
            elif ste_centered:
                # CENTERED (advantage) STE: one fused call computes softmax(s + log w)V — the
                # RENORMALIZED weighting. Forward identical to plain attention at w == 1;
                # d ste_w = P(g.v - g.out). NOTE: this is the pathwise
                # gradient of a DIFFERENT surrogate than the two-call form below (renormalized
                # vs unnormalized read; measured gradient cosine ~0.7), not a variance-reduced
                # version of it — and the subtracted g.out includes window/self keys, so it is
                # not a slate common-mode either. It IS the gradient family the annealed
                # warmup's bias-inside-softmax read trains. Half the exact path's attention cost.
                o = attend(qf, kf, vf, score_mod=mk_mod(torch.log(ste_w).to(qf.dtype)), **kw)
            else:
                # (P * w) @ V for w = ste_w WITHOUT materializing P: with u = log w,
                #   softmax(s+u) V * exp(lse(s+u) - lse(s)) == sum_k P_k e^{u_k} v_k
                # identically in (q, k, v, u), so the output AND every gradient match the gather
                # path's post-softmax multiply (d ste_w = P (g.v), uncentered). Both calls stay
                # fused; the second (u = 0) exists because backward needs lse(s) as a separate
                # node -- its -P.D path uncenters d(ste_w) and cancels lse_u's spurious q/k terms
                # (torch flex backward folds grad_logsumexp into the score grad).
                u = torch.log(ste_w).to(qf.dtype)
                o, lse_u = attend(qf, kf, vf, score_mod=mk_mod(u), return_lse=True, **kw)
                lse0 = attend(qf, kf, vf, score_mod=mk_mod(torch.zeros_like(u.detach())),
                              return_lse=True, **kw)[1]
                o = o * torch.exp(lse_u - lse0).to(o.dtype).unsqueeze(-1)
            o = o.transpose(1, 2).reshape(B, T * C, cfg.d_model)
            x = x + blk.attn.out(o)
            return x + blk.ffn(blk.n2(x))

        def attend_queries(t0, t1):
            nt = t1 - t0
            idx = mem_idx[:, t0:t1]
            win_idx = (torch.arange(t0, t1, device=dev)[:, None] - w
                       + torch.arange(w, device=dev)[None]).clamp(min=0)

            if cap is not None:                     # each kept chunk at most `cap` tokens before the query chunk
                starts = torch.maximum(idx * C, torch.arange(t0, t1, device=dev)[None, :, None] * C - cap)
                cos, sin = rope_tables(starts[..., None] + torch.arange(C, device=dev), Dh, cfg.rope_theta, dt)
                mem_k = apply_rope(ks[b_idx, idx], cos[:, :, :, None], sin[:, :, :, None])
            elif mem_cos is None:                                         # original positions
                mem_k = ks_own[b_idx, idx]                                 # [B,nt,M,H,C,Dh]
            else:                                                         # reindex positions
                mem_k = apply_rope(ks[b_idx, idx], mem_cos[None, t0:t1, :, None],
                                   mem_sin[None, t0:t1, :, None])
            if seg is not None:
                mem_k = mem_k + (seg if seg_keep is None else seg * seg_keep[:, t0:t1, :, None, None, None].to(seg.dtype))
            win_k = ks_own[:, win_idx] if w else ks_own.new_empty(B, nt, 0, H, C, Dh)

            def flat(t):                                                  # [B,nt,n,H,C,Dh] -> [B,nt,H,nC,Dh]
                return t.permute(0, 1, 3, 2, 4, 5).reshape(B, nt, H, -1, Dh)

            K = torch.cat([flat(mem_k), flat(win_k), ks_own[:, t0:t1]], 3)
            del mem_k, win_k
            mem_v = vs[b_idx, idx]
            win_v = vs[:, win_idx] if w else vs.new_empty(B, nt, 0, H, C, Dh)
            V = torch.cat([flat(mem_v), flat(win_v), vs[:, t0:t1]], 3)
            del mem_v, win_v
            q = qr[:, t0:t1]

            if ste_w is None:                            # fused kernel: no logit/prob materialization
                tb = lambda t: t.permute(1, 0, 2, 3, 4).reshape(nt, B * H, -1, Dh)
                o = F.scaled_dot_product_attention(tb(q), tb(K), tb(V),
                                                   attn_mask=sdpa_mask[t0:t1], dropout_p=dropout_p)
                return o.view(nt, B, H, C, Dh).permute(1, 0, 3, 2, 4).reshape(B, nt * C, cfg.d_model)

            logits = (q @ K.transpose(-1, -2)) / (Dh ** 0.5)              # [B,nt,H,C,Nk]
            neg = torch.finfo(logits.dtype).min  # autocast logits can differ from embeddings
            valid = key_valid[t0:t1]
            logits = logits.masked_fill(~valid[None, :, None, None], neg)
            logits[..., -C:] = logits[..., -C:].masked_fill(causal, neg)
            a = torch.softmax(logits, dim=-1)
            if ATTN_CAPTURE is not None:
                ATTN_CAPTURE.append((t0, a.detach()))
            key_w = torch.cat([ste_w[:, t0:t1, :, None].expand(B, nt, M, C).reshape(B, nt, M * C),
                               torch.ones(B, nt, (w + 1) * C, dtype=dt, device=dev)], 2)
            a = a * key_w[:, :, None, None]
            if ste_centered:                          # renormalized weighting == softmax(s + log w):
                a = a / a.sum(-1, keepdim=True).clamp_min(torch.finfo(dt).tiny)   # the centered reference
            a = F.dropout(a, dropout_p, model.training)
            return (a @ V).permute(0, 1, 3, 2, 4).reshape(B, nt * C, cfg.d_model)

        qstep = max(1, max_query_batch_steps // B)
        o = torch.cat([attend_queries(t0, min(t0 + qstep, T)) for t0 in range(0, T, qstep)], 1)
        x = x + blk.attn.out(o)
        return x + blk.ffn(blk.n2(x))

    for blk in model.blocks:                          # checkpointing: keep only the 19MB inter-layer
        if grad_checkpoint and torch.is_grad_enabled():                    # states, recompute the ~GB of
            x = torch.utils.checkpoint.checkpoint(layer, x, blk, use_reentrant=False)  # per-layer internals in backward
        else:
            x = layer(x, blk)

    h = x.view(B, T, C, cfg.d_model)
    logits = F.linear(model.norm(x), model.tok.weight)[:, :L] if need_logits else None
    return (logits, h) if return_h else logits


def forward_annealed(model: SSAModel, input_ids: torch.Tensor, logw: torch.Tensor, *,
                     return_h: bool = False, grad_checkpoint: bool = False,
                     embeddings: torch.Tensor | None = None,
                     membership: Membership | None = None):
    """SOFT-PHASE read: every query attends ALL prior
    chunks — ghosts included — through the chunk-granular additive log-survival bias
    `logw` [B, T, T] (query chunk, key chunk), inside the softmax. Chunk-causality IS plain token
    causality here (a strictly earlier chunk is entirely earlier), so the whole read is ONE dense
    causal SDPA with a float mask; logw == 0 is therefore exactly full causal attention, and
    logw -> -inf on ghosts / 0 on residents is exactly forward_parallel's hard read.

    The legacy call omits slot bias. With `membership`, current resident keys receive their
    hard-reader slot bias; ghosts/window/self do not. This preserves pretrained slot weights
    through a new soft phase and has the same hard-mask limit, including slot gradients.
    Positions are original; `reindex` has no meaning for ghosts without slots.

    MEMORY: the expanded float mask costs [B, T*C, T*C]; attention backend selection depends on
    dtype/device and mask gradients. A float mask does not universally force materialized
    scores: the H100 soft-SDPA probes used efficient attention. Math SDPA additionally stores
    [B, H, T*C, T*C] scores per layer. Longer sequences need a measured memory/runtime budget;
    this dense soft read does not inherit the hard reader's sparse-attention savings."""
    cfg = model.cfg
    dropout_p = cfg.dropout if model.training else 0.0
    if cfg.position_mode != "original":
        raise ValueError("forward_annealed reads at original rope positions only")
    B, L = input_ids.shape
    C, H = cfg.chunk_size, cfg.n_heads
    Dh, dev = cfg.d_model // H, input_ids.device
    ids = F.pad(input_ids, (0, (-L) % C), value=cfg.pad_id) if L % C else input_ids
    T = ids.size(1) // C
    if membership is not None and membership.residents.shape != (B, T, cfg.mem_chunks):
        raise ValueError("membership shape must match batch, query chunks, and memory slots")
    x = model.tok(ids) if embeddings is None else embeddings
    if x.shape != (B, T * C, cfg.d_model) or logw.shape != (B, T, T):
        raise ValueError(f"expected embeddings {(B, T * C, cfg.d_model)} and logw {(B, T, T)}, "
                         f"got {tuple(x.shape)} and {tuple(logw.shape)}")
    x = model.drop(x)
    own_cos, own_sin = _geometry(cfg, T, Dh, x.dtype, dev)[:2]
    tri = torch.triu(torch.ones(T * C, T * C, dtype=torch.bool, device=dev), 1)
    mask = logw.repeat_interleave(C, 1).repeat_interleave(C, 2).to(x.dtype) \
               .masked_fill(tri, torch.finfo(x.dtype).min)[:, None]        # [B, 1, T*C, T*C]

    def layer(x, blk):
        q, ks, vs = blk.attn.qkv(blk.n1(x)).view(B, T, C, 3, H, Dh).permute(3, 0, 1, 4, 2, 5)
        ks, vs = blk.attn.storage(ks, vs)
        flat = lambda z: z.permute(0, 2, 1, 3, 4).reshape(B, H, T * C, Dh)   # [B,T,H,C,Dh] -> [B,H,L,Dh]
        rope = lambda z: apply_rope(z, own_cos[None, :, None], own_sin[None, :, None])
        qr, read_mask = rope(q), mask
        if membership is not None and getattr(cfg, "seg_bias", True):
            slot = torch.einsum('bthcd,mhd->bthcm', qr, model.seg.view(-1, H, Dh)) / Dh**0.5
            live = membership.valid[None] & membership.residents.ge(0)
            slot = slot.masked_fill(~live[:, :, None, None], 0)
            idx = membership.residents.clamp_min(0)[:, :, None, None].expand_as(slot)
            bias = slot.new_zeros(B, T, H, C, T).scatter_add(-1, idx, slot)
            bias = bias.permute(0, 2, 1, 3, 4).reshape(B, H, T*C, T).repeat_interleave(C, -1)
            read_mask = mask + bias
        query, key, value = flat(qr), flat(rope(ks)), flat(vs)
        # Torch 2.11 saves efficient-SDPA LSE only when a Q/K/V input needs grad.
        # This unused activation derivative preserves mask/scorer gradients with frozen weights.
        if (torch.is_grad_enabled() and read_mask.requires_grad
                and not any(t.requires_grad for t in (query, key, value))):
            query = query.detach().requires_grad_(True)
        o = F.scaled_dot_product_attention(query, key, value,
                                          attn_mask=read_mask, dropout_p=dropout_p)
        x = x + blk.attn.out(o.transpose(1, 2).reshape(B, T * C, cfg.d_model))
        return x + blk.ffn(blk.n2(x))

    for blk in model.blocks:
        x = (torch.utils.checkpoint.checkpoint(layer, x, blk, use_reentrant=False)
             if grad_checkpoint and torch.is_grad_enabled() else layer(x, blk))
    logits = F.linear(model.norm(x), model.tok.weight)[:, :L]
    return (logits, x.view(B, T, C, cfg.d_model)) if return_h else logits


class TokenScorer(nn.Module):
    """The token-level counterpart of ssa.Scorer: the SAME head structure — per-unit CLS
    readout over [M residents ++ candidate ++ window] — but fed RAW TOKEN EMBEDDINGS instead
    of backbone hiddens (the compute-reuse ablation). Resident-aware and re-scoring like the
    hidden scorer; `dim`/`layers` set how much computation the head can spend recovering what
    the backbone would have handed it for free."""

    def __init__(self, cfg, dim: int = 128, layers: int = 1, age_gain: float = 0.0,
                 pos_feats: bool = False, mode: str = "rescore"):
        super().__init__()
        # mode (score_mode, the component ablations): 'rescore' re-scores every resident
        # at every eviction; 'entry' and 'chunk' give each chunk ONE lifelong score (see
        # entry_table). A plain attribute, not a parameter: checkpoints load unchanged.
        if mode not in SCORE_MODES or (mode != "rescore" and (age_gain or pos_feats)):
            raise ValueError("score modes 'entry'/'chunk' support the plain scorer only")
        self.mode = mode
        from types import SimpleNamespace
        shim = SimpleNamespace(d_model=dim, d_ff=4 * dim, dropout=cfg.dropout)
        self.M = cfg.mem_chunks
        self.inp = nn.Linear(cfg.d_model, dim, bias=False)
        self.seg = nn.Embedding(cfg.mem_chunks + 2, dim)
        self.pos = nn.Embedding(cfg.chunk_size, dim)
        # 0.02 like every other embedding in the project (ssa.py init; the *0.02 on cls below
        # was always the intended scale). nn.Embedding's N(0,1) default left pos/seg ~86x
        # larger than the content features they are added to: the scorer started near
        # content-blind (position-dominated = FIFO-shaped), and chunk_cls summaries were
        # ~890x dominated by the shared seg constant (pairwise cosine 1.0000), which capped
        # the retrieval head at chance.
        nn.init.normal_(self.seg.weight, 0.0, 0.02)
        nn.init.normal_(self.pos.weight, 0.0, 0.02)
        self.cls = nn.Parameter(torch.randn(dim) * 0.02)
        self.blocks = nn.ModuleList(
            nn.ModuleDict(dict(n1=RMSNorm(dim), attn=ScorerMHA(dim, 4, cfg.dropout),
                               n2=RMSNorm(dim), ffn=SwiGLU(shim))) for _ in range(layers))
        self.head = nn.Linear(dim, 1, bias=False)
        # Both priors default OFF and add NO parameters when off, so banked checkpoints load
        # bit-exact. age_gain: one scalar on a slot-index ramp (slate is oldest-first, so gain
        # 1.0 = exact drop-oldest at a fresh init; a FREE parameter — gradient may drive it to
        # zero or negative, so non-recency optima are not capped: initialization, not
        # regularization). pos_feats: each slate item's normalized absolute chunk position
        # (fixed /1024-chunk scale, NOT cfg.max_seq_len — eval-time max_seq_len bumps must not
        # shift the feature), projected into its readout token.
        self.age_gain = nn.Parameter(torch.tensor(float(age_gain))) if age_gain else None
        self.posf = nn.Linear(1, dim, bias=False) if pos_feats else None

    def forward(self, res, cand, win, slate_pos=None, cand_seg=False):  # [B,M,C,d],[B,1,C,d],[B,w,C,d]
        B, _, C, _ = res.shape
        x = self.inp(torch.cat([res, cand], dim=1)) + self.pos.weight[None, None]  # [B,M+1,C,dim]
        ns = x.size(1)
        ids = torch.arange(ns, device=x.device)
        if cand_seg:              # a short slate's candidate keeps the candidate segment M (a no-op
            ids[-1] = self.M      # on full slates, where the candidate already sits in slot M)
        x = x + self.seg(ids)[None, :, None, :]
        toks = [x.reshape(B, ns * C, -1)]
        if win.size(1) > 0:
            wn = win.size(1)
            wseg = self.seg(torch.full((wn,), self.M + 1, device=x.device))
            toks.append((self.inp(win) + self.pos.weight[None, None] +
                         wseg[None, :, None, :]).reshape(B, wn * C, -1))
        cls = (self.cls + self.seg(ids))[None].expand(B, ns, -1)
        if self.posf is not None and slate_pos is not None:
            cls = cls + self.posf(slate_pos[..., None].to(cls.dtype))
        y = torch.cat([cls] + toks, dim=1)
        for blk in self.blocks[:-1]:
            y = y + blk["attn"](blk["n1"](y))
            y = y + blk["ffn"](blk["n2"](y))
        if self.blocks:
            blk = self.blocks[-1]; cls = y[:, :ns]
            cls = cls + blk["attn"].forward_queries(blk["n1"](cls), blk["n1"](y))
            y = cls + blk["ffn"](blk["n2"](cls))
        s = self.head(y[:, :ns]).squeeze(-1)          # [B, M+1] (higher = keep, argmin dropped)
        if self.age_gain is not None:
            s = s + self.age_gain * (torch.arange(ns, device=s.device, dtype=s.dtype)
                                     / max(ns - 1, 1))
        return s

    def chunk_cls(self, feats: torch.Tensor) -> torch.Tensor:
        """Standalone per-chunk CLS summaries for the recovery-v2 store: the scorer's OWN chunk
        encoder (inp + within-chunk positions + the candidate segment + CLS readout through the
        same blocks), run on every chunk in isolation — no residents, no window, so a chunk's
        summary is independent of memory state and can be written ONCE (the store semantics;
        pooled representative vectors are the documented failure mode of training-free
        retrieval).
        [B, T, C, d] -> [B, T, dim]."""
        B, T, C, _ = feats.shape
        seg_c = self.seg.weight[self.M]                            # the candidate segment
        x = (self.inp(feats) + self.pos.weight[None, None] + seg_c).reshape(B * T, C, -1)
        y = torch.cat([(self.cls + seg_c).expand(B * T, 1, -1), x], dim=1)
        for blk in self.blocks[:-1]:
            y = y + blk["attn"](blk["n1"](y))
            y = y + blk["ffn"](blk["n2"](y))
        if self.blocks:
            blk = self.blocks[-1]; c = y[:, :1]
            c = c + blk["attn"].forward_queries(blk["n1"](c), blk["n1"](y))
            y = c + blk["ffn"](blk["n2"](c))
        return y[:, 0].view(B, T, -1)


class LocalScorer(nn.Module):
    """DEPRECATED as an experiment arm (2026-07-23): the fully-parallel scorer arm is retired; the
    apex arm is the semiparallel one (token_train.py --scorer-mode semi). Kept for test coverage.

    Parallel-token-only scorer: grade chunk j with a transformer over the raw token embeddings
    of chunks [j-r .. j+r] ONLY (memory-independent), so membership is closed-form prefix-top-M —
    nothing sequential anywhere. Sequence edges are padded with LEARNED boundary chunks ([FIRST]
    before chunk 0, [LAST] after chunk T-1), so the first/last chunks are graded on equal footing
    and every neighborhood has the same size. Higher score = keep."""

    def __init__(self, cfg, radius: int = 1, dim: int | None = None, layers: int = 1):
        super().__init__()
        from types import SimpleNamespace
        dim = dim or cfg.d_model
        shim = SimpleNamespace(d_model=dim, d_ff=4 * dim, dropout=cfg.dropout)
        self.radius = radius
        self.inp = nn.Linear(cfg.d_model, dim, bias=False)
        self.first = nn.Parameter(torch.randn(cfg.chunk_size, cfg.d_model) * 0.02)   # [FIRST] boundary chunk
        self.last = nn.Parameter(torch.randn(cfg.chunk_size, cfg.d_model) * 0.02)    # [LAST] boundary chunk
        self.seg = nn.Embedding(2 * radius + 1, dim)           # neighborhood-position embedding
        self.pos = nn.Embedding(cfg.chunk_size, dim)
        nn.init.normal_(self.seg.weight, 0.0, 0.02)            # same N(0,1)-default bug and fix
        nn.init.normal_(self.pos.weight, 0.0, 0.02)            # as TokenScorer (2026-08-03)
        self.cls = nn.Parameter(torch.randn(dim) * 0.02)
        self.blocks = nn.ModuleList(
            nn.ModuleDict(dict(n1=RMSNorm(dim), attn=ScorerMHA(dim, 4, cfg.dropout),
                               n2=RMSNorm(dim), ffn=SwiGLU(shim))) for _ in range(layers))
        self.head = nn.Linear(dim, 1, bias=False)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:    # feats [B, T, C, d] -> scores [B, T]
        B, T, C, d = feats.shape
        r = self.radius
        f = torch.cat([self.first[None, None].expand(B, r, C, d), feats,
                       self.last[None, None].expand(B, r, C, d)], 1)
        hood = torch.stack([f[:, i:i + T] for i in range(2 * r + 1)], 2)          # [B, T, 2r+1, C, d]
        x = (self.inp(hood) + self.seg.weight.view(1, 1, 2 * r + 1, 1, -1) +
             self.pos.weight.view(1, 1, 1, C, -1))
        y = torch.cat([(self.cls + self.seg.weight[r])[None, None, None].expand(B, T, 1, -1),
                       x.reshape(B, T, -1, x.size(-1))], 2).reshape(B * T, -1, x.size(-1))
        for blk in self.blocks[:-1]:
            y = y + blk["attn"](blk["n1"](y))
            y = y + blk["ffn"](blk["n2"](y))
        if self.blocks:
            blk = self.blocks[-1]; cls = y[:, :1]
            cls = cls + blk["attn"].forward_queries(blk["n1"](cls), blk["n1"](y))
            y = cls + blk["ffn"](blk["n2"](cls))
        return self.head(y[:, 0]).view(B, T)


def decide_frozen(scores: torch.Tensor):
    """Drop the lowest frozen score among [residents, candidate] — freeze-at-admission.
    With static scores this equals prefix-top-M membership (induction over admissions)."""
    return lambda e, k, full_ids: scores.gather(1, full_ids).argmin(1)


def empty_membership(B: int, T: int, cfg, device) -> Membership:
    """No-memory Membership: forward_parallel under it attends window+self only (all memory
    columns masked, no gradient leaks through them) — the 'local prefill'."""
    M, Ml = cfg.mem_chunks, live_mem(cfg)
    z = lambda *shape: torch.zeros(*shape, dtype=torch.long, device=device)
    return Membership(torch.full((B, T, M), -1, dtype=torch.long, device=device),
                      torch.zeros(T, M, dtype=torch.bool, device=device), z(B, 0, Ml + 1), z(B, 0, Ml), z(B, 0))


def frozen_features(model: SSAModel, input_ids: torch.Tensor, source: str) -> torch.Tensor:
    """Memory-independent per-chunk features for the frozen scorer: 'tokens' = raw embeddings
    (the token scorer adds within-chunk positions), 'prefill' = window-only forward hiddens.
    'tokens' carries grad into model.tok, which is TIED to the LM head — callers that must not
    let the scorer's losses rewrite the vocabulary detach at their own call site (token_train's
    --detach-scorer-emb), so the reader keeps the live tensor."""
    cfg = model.cfg
    B, L = input_ids.shape
    C = cfg.chunk_size
    ids = F.pad(input_ids, (0, (-L) % C), value=cfg.pad_id) if L % C else input_ids
    T = ids.size(1) // C
    if source == "tokens":
        return model.tok(ids).view(B, T, C, cfg.d_model)
    _, h = forward_parallel(model, input_ids, empty_membership(B, T, cfg, ids.device),
                            return_h=True, need_logits=False)
    return h


def frozen_ste_w(scores: torch.Tensor, mem: Membership, cfg) -> torch.Tensor | None:
    """Forward-hard/backward-soft read weights for frozen scores: value == 1, gradient of
    sigma((s_resident - bar)/tau) with bar = running max of dropped scores (detached threshold).
    Same step alignment as training_pass: reads at chunk step k use decision k-1."""
    B, E = mem.decisions.shape
    if E == 0:
        return None
    M, T = cfg.mem_chunks, mem.residents.size(1)
    Ml = live_mem(cfg)                                        # tail slots: constant 1, no gradient
    bar = scores.gather(1, mem.decisions).cummax(1).values.detach()               # [B, E]
    s_res = scores.gather(1, mem.residents.clamp(min=0).reshape(B, -1)).view(B, T, M)[..., :Ml]
    ones_rows = min(T, cfg.window_chunks + Ml + 1)
    soft = torch.sigmoid((s_res[:, ones_rows:] - bar[:, : T - ones_rows, None]) / cfg.ste_temp)
    w = soft + (1 - soft).detach()                                                # forward == 1 exactly
    if Ml < M:
        w = torch.cat([w, torch.ones(B, w.size(1), M - Ml, dtype=scores.dtype, device=scores.device)], 2)
    return torch.cat([torch.ones(B, ones_rows, M, dtype=scores.dtype, device=scores.device), w], 1)


def ema_smooth(scores: torch.Tensor, mem: Membership, beta: float) -> torch.Tensor:
    """The smoothed decision scores sweep_decisions' running EMA state would hold, reconstructed
    from batched raw scores [B, E, M+1] along `mem`'s recorded slot lineage: residents smooth
    across rounds, the candidate enters raw, survivors carry their value through mem.keep's
    reindexing. O(E) elementwise ops + gathers, no scorer calls. Self-consistent at the fixed
    point (the lineage is the trajectory the smoothed argmin itself produces)."""
    out = scores.clone()
    st = scores[:, 0, :-1]
    for e in range(mem.E):
        cur = beta * st + (1 - beta) * scores[:, e, :-1]
        out[:, e, :-1] = cur
        st = torch.cat([cur, scores[:, e, -1:]], 1).gather(1, mem.keep[:, e])
    return out


def solve_mask(model: SSAModel, input_ids: torch.Tensor, iters, *, init: str = "recency",
               sweep: str = "jacobi", stats: dict | None = None):
    """Fixed-point iteration to the sequential mask: t x {parallel forward -> decision resweep}.
    `iters`: int, or "conv" (until drift == 0; guaranteed <= E). Returns (Membership, drift list).
    `sweep`: how the decision channel updates within each iteration. "jacobi" (default) scores
    all E steps in ONE batched call against the previous iterate's memory contents; "gs"
    (Gauss-Seidel, the original) makes E sequential scorer calls, each seeing this sweep's
    earlier updates. Both keep the <=E exactness guarantee (decision e depends only on
    decisions before it, so each iteration extends the exact prefix under either rule); gs
    propagates a flip through the whole suffix within one sweep and may need fewer iterations,
    jacobi's sweeps are one kernel batch instead of E launch-bound micro-calls.
    cfg.score_ema > 0: the decision channel argmins over ema_smooth'd scores (jacobi) /
    sweep_decisions' running state (gs) — same trajectory as sequential-with-EMA at the fixed point.
    `stats` (jacobi only): mechanism diagnostics, filled per sweep — "flips" (count of decisions
    that changed vs the previous iterate), "flip_margins" / "stable_margins" (|second-best −
    best| decision-score gaps at changed vs unchanged sites). Distinguishes the near-tie crawl
    hypothesis (few flips per sweep, tiny margins at flip sites) from gross-perturbation flips."""
    cfg = model.cfg
    assert cfg.dropout == 0.0, "Jacobi mask solving requires dropout=0"
    B, L = input_ids.shape
    T = n_chunks(L, cfg.chunk_size)
    mem = replay(B, T, cfg, input_ids.device, decide_recency(cfg.chunk_size))
    drifts = []
    if mem.E == 0:
        return mem, drifts
    beta = getattr(cfg, "score_ema", 0.0)
    with torch.no_grad():
        for _ in range(mem.E if iters == "conv" else iters):
            _, h = forward_parallel(model, input_ids, mem, return_h=True, need_logits=False)
            if sweep == "jacobi":                             # decision channel Jacobi too: ONE batched
                scores = batched_scorer(model.scorer, h, mem, cfg)         # scorer call vs the previous
                dscores = ema_smooth(scores, mem, beta) if beta else scores          # iterate [B, E, M+1]
                drop = mem.cands.gather(2, dscores.argmin(2, keepdim=True)).squeeze(2)
                new = replay(B, T, cfg, input_ids.device, decide_from_or_recency(drop, cfg.chunk_size))
                if stats is not None:
                    flip = new.decisions != mem.decisions
                    two = dscores.topk(2, dim=2, largest=False).values
                    margin = two[..., 1] - two[..., 0]
                    stats.setdefault("flips", []).append(int(flip.sum()))
                    stats.setdefault("flip_margins", []).append(margin[flip].cpu())
                    stats.setdefault("stable_margins", []).append(margin[~flip].cpu())
            else:                                             # "gs": E sequential scorer calls, decision e
                new = sweep_decisions(model.scorer, h, T, cfg)             # sees this sweep's earlier updates
            drifts.append((new.decisions != mem.decisions).float().mean().item())
            mem = new
            if iters == "conv" and drifts[-1] == 0.0:
                break
    return mem, drifts


def batched_scorer(scorer, feats: torch.Tensor, mem: Membership, cfg, e_offset: int = 0) -> torch.Tensor:
    """`scorer` over all E decision steps in one call (residents fixed by `mem`) -> [B, E, M+1].
    feats = hiddens (hidden-level) or token embeddings (token-level). `e_offset`: when `mem` is
    an E-slice of a larger membership, the global index of its first decision (window lookup)."""
    B, T, C, d = feats.shape
    Ml, w, E = live_mem(cfg), cfg.window_chunks, mem.E
    b = torch.arange(B, device=feats.device)[:, None, None]
    mem_f = feats[b, mem.cands[:, :, :Ml]]                                # [B, E, Ml, C, d]
    cand_f = feats[b, mem.cands[:, :, Ml:]]                               # [B, E, 1, C, d]
    ks = w + Ml + e_offset + torch.arange(E, device=feats.device)
    win_f = feats[:, ks[:, None] - w + 1 + torch.arange(w, device=feats.device)[None]]  # [B, E, w, C, d]
    kw = ({"slate_pos": (mem.cands.float() / 1024.0).reshape(B * E, Ml + 1)}
          if getattr(scorer, "posf", None) is not None else {})
    scores = scorer(mem_f.reshape(B * E, Ml, C, d), cand_f.reshape(B * E, 1, C, d),
                    win_f.reshape(B * E, w, C, d), **kw)
    return scores.view(B, E, Ml + 1)


SCORE_MODES = ("rescore", "entry", "chunk")


def chunk_scores(scorer, feats: torch.Tensor) -> torch.Tensor:
    """score_mode 'chunk': every chunk scored ALONE by the same scorer, head(chunk_cls(chunk)),
    with no residents and no window. [B, T, C, d] -> [B, T]."""
    return scorer.head(scorer.chunk_cls(feats)).squeeze(-1)


def entry_table(scorer, feats: torch.Tensor, cfg, mem: Membership | None = None,
                batched=None) -> torch.Tensor:
    """Lifelong per-chunk scores [B, T] for score_mode 'entry'/'chunk' (the component ablations).
    Each chunk is scored ONCE, when it leaves the window, and keeps
    that score. 'entry' reads the candidate's output of the full contextual scorer at that
    moment: chunks admitted before memory fills against residents 0..j-1 (candidate segment
    kept), later chunks from the slates recorded in `mem` through `batched` (default
    batched_scorer; candidate of event e = chunk Ml + e). Without `mem` only the pre-fill
    entries are set: the sweep fills the rest as it goes. Unset entries are 0 and never read."""
    if scorer.mode == "chunk":
        return chunk_scores(scorer, feats)
    B, T = feats.shape[:2]
    Ml, w = live_mem(cfg), cfg.window_chunks
    cols = [scorer(feats[:, :j], feats[:, j:j + 1], feats[:, j + 1:j + 1 + w], cand_seg=True)[:, -1:]
            for j in range(min(Ml, max(T - w, 0)))]
    if mem is not None and mem.E:
        cols.append((batched or batched_scorer)(scorer, feats, mem, cfg)[..., -1])
    s = torch.cat(cols, 1) if cols else feats.new_zeros(B, 0)
    return F.pad(s, (0, T - s.size(1)))


def entry_slate_scores(scorer, feats: torch.Tensor, mem: Membership, cfg, batched=None) -> torch.Tensor:
    """batched_scorer's drop-in for score_mode 'entry'/'chunk': [B, E, M+1] slates in which
    every chunk carries its lifelong entry score. Soft-phase drop probabilities, STE weights,
    distillation and recovery credit therefore all read entry scores, and each score's
    gradient flows into the one event that produced it."""
    return entry_table(scorer, feats, cfg, mem, batched).gather(1, mem.cands.flatten(1)).view_as(mem.cands)


def checkpointed_batched_scorer(scorer, feats: torch.Tensor, mem: Membership, cfg,
                                max_batch_steps: int = 2048) -> torch.Tensor:
    """Exact `batched_scorer` in checkpointed E-slices, bounding each scorer call to at most
    `max_batch_steps` B*E instances. Outputs remain one [B,E,M+1] tensor; slice activations are
    recomputed in backward instead of retained together."""
    if mem.E == 0:
        return feats.new_empty(feats.size(0), 0, live_mem(cfg) + 1)
    step = max(1, max_batch_steps // feats.size(0))

    def sliced(f, e0, e1):
        sl = Membership(mem.residents, mem.valid, mem.cands[:, e0:e1],
                        mem.keep[:, e0:e1], mem.decisions[:, e0:e1])
        return batched_scorer(scorer, f, sl, cfg, e_offset=e0)

    return torch.cat([torch.utils.checkpoint.checkpoint(
        sliced, feats, e0, min(e0 + step, mem.E), use_reentrant=False)
        for e0 in range(0, mem.E, step)], dim=1)


def training_pass(model: SSAModel, input_ids: torch.Tensor, mem: Membership, *,
                  ste: str = "coupled", h_nograd: torch.Tensor | None = None,
                  grad_checkpoint: bool = False, return_scores: bool = False):
    """Grad-carrying forward under a fixed mask, reproducing sequential training's gradient paths.
    Returns (logits, sel_d [E, B, M+1], sel_ids [E, B, M+1]) matching `SSAModel.forward(return_select=True)`.

    coupled: forward_A (grad) supplies scorer inputs — the sequential scorer-input->backbone path;
    with values of A and B identical (STE forward == 1), the two graph copies' gradients sum to the
    sequential shared-node gradient. The two-pass trick exists ONLY to route the read-weight STE
    (ste_w depends on scores, which depend on the forward). detached: scorer eats no-grad hiddens
    (the decoupling ablation).
    coupled-noread: scorer-input coupling kept, read-weight STE dropped — the exact semantics a
    fused shared-KV attention kernel (flex) would have; scorer learns via recovery + input
    coupling only. With no ste_w there is no two-pass dependency, so ONE grad forward serves both
    the loss and the scorer input (identical gradients by linearity; ~one forward cheaper) — this
    is also the honest cost to compare against `coupled` when pricing the flex build.
    """
    cfg = model.cfg
    assert cfg.dropout == 0.0, "hidden-scorer two-pass training requires dropout=0"
    B, L = input_ids.shape
    C, M, w = cfg.chunk_size, cfg.mem_chunks, cfg.window_chunks
    T = n_chunks(L, C)
    if mem.E == 0:
        logits = forward_parallel(model, input_ids, mem, grad_checkpoint=grad_checkpoint)
        z = logits.new_zeros(0, B, live_mem(cfg) + 1)
        out = logits, z, z.long()
        return out + (z,) if return_scores else out
    score = checkpointed_batched_scorer if grad_checkpoint else batched_scorer
    if ste == "coupled-noread":
        logits, h = forward_parallel(model, input_ids, mem, return_h=True, grad_checkpoint=grad_checkpoint)
        scores = score(model.scorer, h, mem, cfg)
        d = torch.softmax(-scores / cfg.ste_temp, dim=-1)                 # [B, E, M+1]
        out = logits, d.permute(1, 0, 2), (mem.cands * C).permute(1, 0, 2)
        return out + (scores.permute(1, 0, 2),) if return_scores else out
    if ste == "coupled":
        _, h = forward_parallel(model, input_ids, mem, return_h=True, need_logits=False,
                                grad_checkpoint=grad_checkpoint)
    elif h_nograd is not None:
        h = h_nograd.detach()
    else:
        with torch.no_grad():
            _, h = forward_parallel(model, input_ids, mem, return_h=True, need_logits=False)
    scores = score(model.scorer, h, mem, cfg)
    d = torch.softmax(-scores / cfg.ste_temp, dim=-1)                     # [B, E, M+1]
    logits = forward_parallel(model, input_ids, mem, ste_w=ste_weights(d, mem, cfg, T),
                              grad_checkpoint=grad_checkpoint)
    out = logits, d.permute(1, 0, 2), (mem.cands * C).permute(1, 0, 2)
    return out + (scores.permute(1, 0, 2),) if return_scores else out


def ste_weights(d: torch.Tensor, mem: Membership, cfg, T: int) -> torch.Tensor:
    """(1-d)+sg(d) gathered to the kept slots, aligned so reads at step k use decision k-1.
    Delayed eviction: the K tail slots read at constant weight 1 — a tail chunk's lingering
    readability is the lag of a decision already taken, not a choice, and the scorer's gradient
    for that decision already flows through the live keep columns."""
    M, w = cfg.mem_chunks, cfg.window_chunks
    Ml = live_mem(cfg)
    ste_t = (1 - d) + d.detach()
    mem_w = ste_t.gather(2, mem.keep)                                     # [B, E, Ml]
    if Ml < M:
        mem_w = torch.cat([mem_w, torch.ones(d.size(0), mem_w.size(1), M - Ml,
                                             dtype=mem_w.dtype, device=mem_w.device)], 2)
    ones = torch.ones(d.size(0), min(T, w + Ml + 1), M, dtype=mem_w.dtype, device=mem_w.device)
    return torch.cat([ones, mem_w[:, : T - (w + Ml + 1)]], 1)
