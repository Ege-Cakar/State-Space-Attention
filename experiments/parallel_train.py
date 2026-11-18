"""DEPRECATED as an experiment arm (2026-07-23): the hidden arm is retired; the apex arm is the
semiparallel one (`token_train.py --scorer-mode semi`, APEX v3.1). This module is retained because
tests/test_ssa_parallel.py certifies sequential-equivalence through it — do not delete.

Recovery training on the parallel substrate.

Same recipe as the sequential recovery trainer (oracle-warmup -> recovery credit + STE), but the
forward is the Jacobi-mask-iteration parallel pass (needle_task/ssa_parallel.py)
instead of the sequential chunk loop. `--iters t` truncates the mask iteration
(t="conv" iterates to the exact sequential mask); at conv + --ste coupled the
training step is gradient-equivalent to the sequential trainer (test_ssa_parallel.py).
Recovery's search masks are closed-form oracle replays (scorer-free), so the
search is exact at any t; trigger/credit follow the live mask^t trajectory.

    uv run --no-sync python experiments/parallel_train.py --device cuda --oracle-warmup \
      --context-length 768 --needle-length 4 --n-layers 2 --d-model 128 \
      --chunk-size 8 --mem-chunks 4 --window-chunks 1 --epochs 80 --iters 3 \
      --recovery-warmup 15 --credit-step both --recovery-trigger 0.5 --recovery-accept 0.9
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

from needle_task.config import DataConfig, add_data_extra_args, assoc_recall_kwargs, max_example_len, parse_range, range_max
from needle_task.data import CharTokenizer, NeedleDataset, answer_sources, answer_targets, collate_examples, needle_queries
from needle_task.lossy_retention import hop_level
from needle_task.mqar import atomic_mqar, query_evaluation
from needle_task.ssa import build_ssa_model
from needle_task.retrieval import (chunk_visibility, failure_inputs, nominate, platt_prob,
                                   position_reps, retrieval_cosine, summary_vectors, trigger_features)
from needle_task.ssa_parallel import (batched_scorer, cat_memberships, checkpointed_batched_scorer,
                                      decide_from, decide_oracle, forward_parallel, frozen_features,
                                      live_mem, n_chunks, reader_eval, replay, solve_mask, standardize_scores,
                                      sweep_decisions, training_pass)
from needle_task.train import (Curriculum, answer_counts, answer_matches, grad_noise_probe, model_config,
                               noise_groups, num_parameters, save_checkpoint, stage_loaders, wandb_context)
from tqdm import tqdm
from grpo_train import per_example_answer_loss, oracle_keep_from_spans, make_loader


def parse_iters(s: str):
    return s if s == "conv" else int(s)


def choose_device(name: str) -> torch.device:
    """cuda -> mps -> cpu on auto (train.py's choose_device needs its lazy load_torch)."""
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="copy"); p.add_argument("--haystack", default="filler")
    p.add_argument("--train-examples", type=int, default=1000)
    p.add_argument("--context-length", default="192"); p.add_argument("--num-needles", default="1")
    p.add_argument("--needle-length", default="4"); p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--payload-vocab-size", type=int, default=10); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-layers", type=int, default=2); p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4); p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.0); p.add_argument("--rope-theta", type=float, default=10_000.0)
    p.add_argument("--chunk-size", type=int, default=8); p.add_argument("--mem-chunks", type=int, default=4)
    p.add_argument("--window-chunks", type=int, default=1); p.add_argument("--ste-temp", type=float, default=1.0)
    p.add_argument("--position-mode", choices=["original", "reindex"], default="original")
    p.add_argument("--epochs", type=int, default=60); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--stop-at-exact", type=float, default=0.0)
    p.add_argument("--stop-patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0); p.add_argument("--device", default="auto")
    p.add_argument("--locality-examples", type=int, default=64)
    p.add_argument("--generation-examples", type=int, default=128)
    p.add_argument("--max-head-frac", type=float, default=0.0)       # 0 disables; comparison runs use 0.30
    p.add_argument("--iters", type=parse_iters, default="conv")        # THE mask-iteration knob: training, recovery, eval, probe
    p.add_argument("--sweep", choices=["jacobi", "gs"], default="jacobi")  # decision-channel update per iteration (see solve_mask)
    p.add_argument("--score-ema", type=float, default=0.0)             # beta: evict on an EMA of scores over rounds (0 = off)
    p.add_argument("--no-flex", action="store_true")                   # gather+SDPA fallback (torch builds that can't compile flex)
    p.add_argument("--noise-every", type=int, default=25)              # steps between gradient-noise-scale probes (0 = off)
    p.add_argument("--curriculum", action="store_true")                # length curriculum (replaces oracle warmup; label-free)
    p.add_argument("--stage-gate", type=float, default=0.9)            # advance when val acc_memory clears this
    p.add_argument("--stage-max-epochs", type=int, default=20)         # force-advance cap per stage
    p.add_argument("--infer-recovery", action="store_true")            # inference-time recovery at eval: label-free trigger,
    p.add_argument("--infer-trigger", type=float, default=None)        # re-admit C* (self-NLL threshold; default = --recovery-trigger)
    p.add_argument("--search-topk", type=int, default=0)               # hybrid candidate filter: top-k by cosine to the
    p.add_argument("--search-first", type=int, default=0)              # loss-spiking token + first-j chunks + evenly-
    p.add_argument("--search-spread", type=int, default=0)             # spaced sample (all 0 = unfiltered, old behavior)
    p.add_argument("--search-fallback", type=int, default=1)           # examples the filtered pass fails: search the complement
    p.add_argument("--recovery-rescore", action="store_true")          # counterfactuals re-run the SCORER with c protected
    p.add_argument("--distill-frac", type=float, default=0.0)          # first frac of curriculum LENGTHS = pure distill warmup
    p.add_argument("--no-teacher-distill", action="store_true")        # override --distill-frac: do not build/train the twin
    p.add_argument("--distill-weight", type=float, default=1.0)        # (0.4 -> first 2 of 5 stages at the current sizes)
    p.add_argument("--distill-temp", type=float, default=1.0)
    p.add_argument("--ste", choices=["coupled", "coupled-noread", "detached"], default="coupled")
    p.add_argument("--probe-sequential", type=int, default=8)          # examples/epoch audited vs the sequential forward
    p.add_argument("--oracle-warmup", action="store_true")
    p.add_argument("--recovery-warmup", type=int, default=10)
    p.add_argument("--recovery-trigger", type=float, default=0.5)
    p.add_argument("--recovery-accept", type=float, default=0.9)
    p.add_argument("--recovery-weight", type=float, default=64.0)     # on the per-batch-mean credit == old 1.0-on-sum at B=64
    p.add_argument("--recovery-max", type=int, default=0)             # absolute event cap; 0 = auto (recovery-frac * B)
    p.add_argument("--recovery-frac", type=float, default=0.125)      # searched-events fraction of the batch (B/8 default)
    p.add_argument("--search-rows", type=int, default=256)             # rows per tiled search forward (memory cap)
    p.add_argument("--grad-checkpoint", action="store_true")           # recompute layer internals in backward (deep models)
    p.add_argument("--credit-step", choices=["evict", "rerun", "both"], default="both")
    p.add_argument("--credit-advantage", choices=["uniform", "relative"], default="relative")
    p.add_argument("--multi-positive-recovery", action="store_true")   # credit every independently verified C*, not only best
    p.add_argument("--wandb", action="store_true"); p.add_argument("--wandb-project", default="ssa")
    p.add_argument("--wandb-entity"); p.add_argument("--wandb-name")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="offline")
    p.add_argument("--save-dir")
    add_data_extra_args(p)
    args = p.parse_args()
    if args.no_teacher_distill:
        args.distill_frac = 0.0
    return args


def oracle_forward(model, ids, oracle_keep, grad_checkpoint=False):
    """Warmup / search forward under the closed-form oracle mask (scorer-free, exact at any t)."""
    T = n_chunks(ids.size(1), model.cfg.chunk_size)
    mem = replay(ids.size(0), T, model.cfg, ids.device, decide_oracle(oracle_keep, model.cfg.chunk_size))
    return forward_parallel(model, ids, mem, grad_checkpoint=grad_checkpoint)


def edited_decisions(dec, ranked, cand_chunks):
    """'Live policy except keep c' decision vectors (the mask-edit counterfactual), one row per
    candidate. dec [E]: recorded dropped chunk ids. ranked [E, M+1]: each step's scored chunk
    ids sorted most-droppable-first (by the recorded drop softmax). Rules: identical to the
    recorded trajectory until the step that dropped c; there — and at any later step whose
    recorded drop is the currently substituted-out chunk — evict instead the most-droppable
    chunk that is actually present (skipping c and the absent one). The edited memory always
    equals the live memory with exactly one substitution: c in, one worst-scored chunk out."""
    E, K = dec.numel(), cand_chunks.numel()
    out = dec.repeat(K, 1)                                     # [K, E]
    drop_step = {int(c): e for e, c in enumerate(dec.tolist())}
    absent = [-1] * K
    e0 = [drop_step[int(c)] for c in cand_chunks]
    for k, c in enumerate(cand_chunks.tolist()):
        for e in range(e0[k], E):
            if e != e0[k] and int(dec[e]) != absent[k]:        # recorded victim still present: keep the decision
                continue
            victim = next(r for r in ranked[e].tolist() if r != c and r != absent[k])
            out[k, e] = victim; absent[k] = victim
    return out


def _candidate_plan(fired, amask, mem, C, w):
    """Per triggered example: candidate chunk-starts before the answer, excluding chunks the
    model can already attend (memory-resident or window-covered throughout the whole answer
    span; judged at the last answer chunk — the window trails and eviction is irreversible).
    Bookkeeping runs on CPU over tiny tensors: a constant three device syncs per call instead
    of several per triggered example (each sync stalls the whole GPU pipeline)."""
    T = mem.residents.size(1)
    pos = torch.arange(amask.size(1), device=amask.device)
    first = torch.where(amask, pos, amask.size(1)).amin(1).cpu()   # first/last answer position [B]
    last = (amask * pos).amax(1).cpu()
    res, val = mem.residents.cpu(), mem.valid.cpu()
    plan = []                                                  # (example b, its candidate chunk-starts)
    for b in fired:
        kstar = (int(first[b]) - 1) // C
        k_end = min(int(last[b]) // C, T - 1)                  # last answer chunk (multi-chunk answers)
        if kstar < 1:
            continue
        starts = torch.arange(kstar) * C
        resident = res[b, k_end][val[k_end]] * C
        starts = starts[(starts < (k_end - w) * C) & ~torch.isin(starts, resident)]
        if starts.numel():
            plan.append((b, starts))
    return plan


def _candidate_plan_at(anchors, rows, mem, C, w):
    """Position-ANCHORED candidate plan (recovery v2 head nomination): for row b with anchor
    position p, candidates are chunk-starts strictly before the anchor's window that are not
    resident at the anchor's chunk — 'what had been evicted by the time the failure happened',
    replacing _candidate_plan's answer-region anchor. Same CPU bookkeeping pattern."""
    T = mem.residents.size(1)
    res, val = mem.residents.cpu(), mem.valid.cpu()
    anchors = anchors.cpu()                                    # [B], aligned with batch rows
    plan = []
    for b in rows:
        kp = min(int(anchors[b]) // C, T - 1)
        if kp - w < 1:
            continue
        starts = torch.arange(kp - w) * C
        resident = res[b, kp][val[kp]] * C
        starts = starts[~torch.isin(starts, resident)]
        if starts.numel():
            plan.append((b, starts))
    return plan


def candidate_features(model, ids, logits, amask, target_ids=None):
    """(chunk mean token-embedding [B, T, d], loss-spiking answer token's embedding [B, d])
    for the hybrid search filter — all from tensors already in hand (no extra forward)."""
    C = model.cfg.chunk_size
    with torch.no_grad():
        pids = F.pad(ids, (0, (-ids.size(1)) % C), value=model.cfg.pad_id) if ids.size(1) % C else ids
        emb = model.tok(pids)
        chunk_f = emb.view(ids.size(0), -1, C, emb.size(-1)).mean(2)
        targets = ids if target_ids is None else target_ids
        tok_ce = F.cross_entropy(logits[:, :-1].detach().transpose(1, 2), targets[:, 1:], reduction="none")
        m = amask[:, 1:]
        spike = (tok_ce.masked_fill(~m, -1e9)).argmax(1) + 1          # token whose prediction spiked
        return chunk_f, emb[torch.arange(ids.size(0), device=ids.device), spike]


def _filter_candidates(plan, filter_feats, C, topk, firstj, spread):
    """Hybrid candidate subset: top-k chunks by cosine similarity to the spiking token
    (semantic hypothesis), the first-j eligible chunks (structural: cues/instructions live
    early), and an evenly-spaced sample (coverage; deterministic stand-in for random).
    Similarity alone would miss dissimilar-but-causal chunks — the cue chunk is the canonical
    case — hence the hybrid. Cuts the rerun tile ~5x."""
    if filter_feats is None or not (topk or firstj or spread):
        return plan
    chunk_f, spike = (t.cpu() for t in filter_feats)          # one transfer; per-entry topk stays CPU-local
    out = []
    for b, starts in plan:
        n = len(starts)
        if n <= topk + firstj + spread:
            out.append((b, starts))
            continue
        sims = F.cosine_similarity(chunk_f[b, starts // C], spike[b][None], dim=-1)
        idx = set(sims.topk(min(topk, n)).indices.tolist()) if topk else set()
        idx |= set(range(min(firstj, n)))
        if spread:
            idx |= set(torch.linspace(0, n - 1, spread).long().tolist())
        out.append((b, starts[torch.tensor(sorted(idx), device=starts.device)]))
    return out


def mask_edit_fn(model, mem, sel_d, sel_ids):
    """edit_fn(b, cand_chunks) -> Membership: the live trajectory with c protected and, at each
    edited decision, the most-droppable PRESENT chunk (ranked by the recorded drop softmax)
    evicted instead — 'this scorer, forced to keep c'."""
    d_cpu, ids_cpu = sel_d.detach().cpu(), sel_ids.cpu() // model.cfg.chunk_size
    ranked = ids_cpu.gather(2, d_cpu.argsort(2, descending=True))
    dec_cpu = mem.decisions.cpu()

    def edit_fn(b, cand_chunks):
        decs = edited_decisions(dec_cpu[b], ranked[:, b], cand_chunks.cpu())
        return replay(len(cand_chunks), mem.residents.size(1), model.cfg, torch.device("cpu"),
                      decide_from(decs))
    return edit_fn


_FIELD_K: dict = {}
_FIELD_J = 6                                                   # max outlier-set size tested (2 needles
                                                               # straddling chunk boundaries -> <=~5 true
                                                               # positives per row; +1 slack)


def _spacing_dims(n: int) -> tuple[int, int]:
    """(J_eff, m): outlier-set sizes tested and the tail-window width, clamped so j+m < n."""
    m = max(3, min(max(8, int(0.04 * n)), n - _FIELD_J - 2))
    return min(_FIELD_J, n - m - 1), m


def _field_stat(x: torch.Tensor) -> torch.Tensor:
    """SPACING statistic per field row [B, N]: max over j <= J of
    (x_(j+1) - x_(j)) / (x_(j+1+m) - x_(j+1)) — a candidate SET's lead over the runner-up,
    measured in units of the tail's OWN next-m spacings. Tail-self-normalized, so it is stable
    across null shapes: under ANY smooth heavy tail the minimum is a neighbor of the runner-up
    (order-statistic spacings thin gradually), while a causal outlier set sits across a CLIFF.
    Dixon's Q generalized to top-j sets; bulk-scale gap tests fail here because a heavy smooth
    tail puts the min many bulk-scales low while its SPACING stays ordinary."""
    xs = x.sort(1).values
    J, m = _spacing_dims(x.size(1))
    S = x.new_zeros(x.size(0))
    for j in range(1, J + 1):
        num = xs[:, j] - xs[:, j - 1]
        den = (xs[:, j + m] - xs[:, j]).clamp(min=1e-9)
        S = torch.maximum(S, num / den)
    return S


def _field_k(n: int, alpha: float) -> float:
    """k(N, alpha): Monte-Carlo (1-alpha)-quantile of the spacing statistic over iid null
    fields, WORST-CASE over the shape family {normal, t4, left-exponential, left-lognormal}.
    Because the statistic is tail-self-normalized, the heavy members barely inflate k (a
    bulk-scale test covering lognormal cost ALL detection power) — measured null accepts stay
    ~alpha across the family and on out-of-family interpolants, with ~100% detection of a
    planted needle at realistic junk spreads (see test_field_null_and_tau). The old
    normal-only median-MAD bar under-covered catastrophically on broken-reader fields (XL
    collapse, 2026-07-24: 15-26 'passing' per row at nominal alpha=0.05). (A held-out
    bootstrap of the min was considered and REJECTED: the bootstrap is inconsistent for
    extreme order statistics — a resampled min can never undercut the pool's own min, so that
    test degenerates to always-accept.) Affine-invariant -> one cached draw per (N, alpha)."""
    key = (n, round(alpha, 6))
    if key not in _FIELD_K:
        ks = []
        for i, shape in enumerate(("normal", "t4", "exp_left", "lognormal_left")):
            g = torch.Generator().manual_seed(101 + 31 * n + i)
            z = torch.randn(4000, n, generator=g)
            if shape == "t4":                                  # t_4 = Z / sqrt(chi2_4 / 4)
                chi4 = sum(torch.randn(4000, n, generator=g) ** 2 for _ in range(4))
                z = z / (chi4 / 4).sqrt()
            elif shape == "exp_left":                          # heavy LOW tail (loss dips), light high
                z = torch.rand(4000, n, generator=g).clamp(min=1e-9).log()
            elif shape == "lognormal_left":                    # heavier: multiplicative low tail
                z = -z.mul(1.2).exp()
            ks.append(float(_field_stat(z).quantile(1 - alpha)))
        _FIELD_K[key] = max(ks)
    return _FIELD_K[key]


def field_null_bar(row: torch.Tensor, alpha: float) -> float:
    """Recovery v3 sweep-regime acceptance bar, SPACING form: on a full-complement pass the
    field is its own null (C* is always IN the field — it cannot hide in a placebo pool,
    because there is none). Accept only when a candidate set of size j <= J separates from the
    rest of the tail by a CLIFF (spacing statistic > k(N, alpha)); the bar is the midpoint of
    the widest such cliff, so at most J candidates can ever pass — a retention failure has a
    specific cause. No cliff -> -inf (nothing passes). The 0.9 * baseline margin stays as the
    outer gate. Replaces placebos on sweeps (the v2n degeneracy: the field's min beat its own
    subset's min deterministically)."""
    xs = row.sort(0).values
    J, m = _spacing_dims(row.numel())
    k, best_s, jstar = _field_k(row.numel(), alpha), 0.0, 0
    for j in range(1, J + 1):
        s_j = float(xs[j] - xs[j - 1]) / max(float(xs[j + m] - xs[j]), 1e-9)
        if s_j > best_s:
            best_s, jstar = s_j, j
    if best_s <= k:
        return float("-inf")
    return float(xs[jstar - 1] + xs[jstar]) / 2


def _counterfactual_tiles(ids, amask, plan, C, device, edit_fn, rows):
    """Yield the existing flattened counterfactual order in `rows`-sized tiles, constructing
    memberships inside each tile so --search-rows bounds inputs as well as model activations."""
    owners = torch.cat([torch.full((len(starts),), b, dtype=torch.long) for b, starts in plan])
    starts = torch.cat([starts.cpu() for _, starts in plan])
    for r in torch.arange(len(owners)).split(rows):
        bs, ss = owners[r], starts[r]
        edges = [0, *((bs[1:] != bs[:-1]).nonzero().flatten() + 1).tolist(), len(bs)]
        mem = cat_memberships([edit_fn(int(bs[i]), ss[i:j] // C)
                               for i, j in zip(edges[:-1], edges[1:])]).to(device)
        bd = bs.to(device)
        yield bs, ss, ids[bd], amask[bd], mem


@torch.no_grad()
def _counterfactual_losses(model, ids, amask, plan, C, args, device, edit_fn, rescore=None, target_ids=None,
                           *, loss_fn=None):
    losses = []
    with reader_eval(model):
        for owners, starts, ids_r, amask_r, mem_r in _counterfactual_tiles(
                ids, amask, plan, C, device, edit_fn, args.search_rows):
            if rescore is not None:
                mem_r = rescore(ids_r, mem_r, (starts // C).to(device))
            targets = ids_r if target_ids is None else target_ids[owners.to(device)]
            losses.append(per_example_answer_loss(forward_parallel(model, ids_r, mem_r), targets, amask_r)
                          if loss_fn is None else loss_fn(ids_r,targets,amask_r,mem_r,owners.to(device)))
    return torch.cat(losses).cpu()


@torch.no_grad()
def _recovery_baseline(model, ids, amask, baseline, mem, target_ids, *, loss_fn=None):
    """Immediate recovery may receive a stochastic training loss; compare the evaluation reader.

    Deferred flushes already measure their baseline with dropout off and call credit in
    reader_eval mode. Keep that baseline, and every zero-dropout baseline, exactly as supplied.
    """
    if getattr(model.cfg, "dropout", 0.0) and model.training:
        with reader_eval(model):
            targets = ids if target_ids is None else target_ids
            return (per_example_answer_loss(forward_parallel(model, ids, mem), targets, amask)
                    if loss_fn is None else loss_fn(ids,targets,amask,mem,torch.arange(len(ids),device=ids.device)))
    return baseline


def recovery_search(model, ids, amask, baseline, mem, C, args, device, edit_fn, needle_starts=None,
                    filter_feats=None, rescore=None, events=None, propose_fn=None, anchors=None,
                    placebo_n=0, target_ids=None, *, loss_fn=None):
    """Trigger + batched counterfactual search (shared by the softmax and margin credits).
    Candidates: chunk starts before the answer, excluding chunks the model can already attend —
    memory-resident or window-covered throughout the WHOLE answer span (judged at the last
    answer chunk: the window trails and eviction is irreversible, so covered/resident there
    implies covered/resident at every earlier answer read). Each candidate is rerun under
    edit_fn(b, cand_chunks) -> Membership: the LIVE policy with c protected and the
    lowest-scored chunk evicted in its place — reruns are baseline-anchored, so a junk
    candidate scores ~baseline and fails the acceptance test.
    With --multi-positive-recovery, every searched candidate below the unchanged acceptance bar
    is returned; otherwise only the best is returned. --multi-positive-heads splits the two
    consumers: events["accepted"] (head training — InfoNCE positives, trigger label, trust EMA)
    carries the whole passing set while the RETURNED list (scorer credit) keeps the single best.
    Candidate diagnostics always measure both.
    loss_fn, when supplied, receives (ids, targets, answer_mask, edited_membership,
    source_row_indices) and returns per-example task losses. This changes only the
    reader evaluation; candidate selection, acceptance and diagnostics are unchanged.
    Returns (n_fired, accepted [(b, cstar, loss)], n_true_rows, sum_best_loss_reduction)."""
    baseline = _recovery_baseline(model, ids, amask, baseline, mem, target_ids,loss_fn=loss_fn)
    base = baseline.detach().cpu()                             # one sync; all per-example reads below are free
    fired = (base > args.recovery_trigger).nonzero().flatten()
    fired = fired[base[fired].argsort(descending=True)].tolist()   # worst-first under the cap,
    # matching stash_recovery's budget semantics (2026-08-03 audit: positional slicing spent
    # the budget on whichever rows came first in the batch)
    cap = args.recovery_max or max(1, int(ids.size(0) * getattr(args, "recovery_frac", 0.125)))
    # anchors (recovery v2 head nomination): candidates + acceptance are position-anchored —
    # the caller passes windowed acceptance masks AS amask and per-row anchor positions here;
    # otherwise the plan anchors at the answer region (legacy).
    if anchors is not None:
        full_plan = _candidate_plan_at(anchors, fired[:cap], mem, C, model.cfg.window_chunks)
    else:
        full_plan = _candidate_plan(fired[:cap], amask, mem, C, model.cfg.window_chunks)
    # recovery v2: the retrieval head proposes/orders candidates (propose_fn); the score-filter
    # path is the phase-1 default. Either way the fallback pass below still searches the
    # complement, so correctness never depends on proposal quality.
    plan = propose_fn(full_plan) if propose_fn is not None else \
        _filter_candidates(full_plan, filter_feats, C, getattr(args, "search_topk", 0),
                           getattr(args, "search_first", 0), getattr(args, "search_spread", 0))
    if events is not None:
        events["plan"] = full_plan
        events["searched"] = plan                             # the candidates the search RUNS —
        # a truncated plan is not a verified rejection, so the confirmation credit iterates
        # this, never full_plan (2026-08-03 audit)
    if not plan:
        if events is not None:
            events["accepted"] = []
        return len(fired), [], 0, 0.0
    truth = needle_starts.cpu() if needle_starts is not None else None
    # Placebo anchoring (recovery v2): ride N random UNPROPOSED candidates per
    # event through the same batched pass; acceptance must beat the best placebo as well as
    # the baseline. Equal counts keep the null comparison symmetric (max-of-k proposals vs a
    # single placebo would win ~k/(k+1) of the time on pure junk). When head proposals and
    # placebos are exchangeable (untrained head), this correctly accepts ~nothing from the
    # proposals — the fallback pass finds real needles, whose deltas clear the placebo bar.
    plac_best = {}
    if placebo_n:
        g = torch.Generator().manual_seed(int(baseline.sum().item() * 1e3) & 0x7FFFFFFF)
        full_by_b = dict(full_plan)
        plac_plan = []
        for b, starts in plan:
            comp = full_by_b.get(b, starts[:0])
            comp = comp[~torch.isin(comp, starts)]
            if comp.numel():
                sel = comp[torch.randperm(comp.numel(), generator=g)[: min(placebo_n, comp.numel())]]
                plac_plan.append((b, sel))
        if plac_plan:
            pl = _counterfactual_losses(model, ids, amask, plac_plan, C, args, device, edit_fn,
                                        target_ids=target_ids,loss_fn=loss_fn)
            off = 0
            for b, s_ in plac_plan:
                plac_best[b] = float(pl[off: off + len(s_)].min()); off += len(s_)

    diag = {k: 0.0 for k in ("rows", "searched", "passing", "secondary", "multi_rows",
                             "positive_rows", "truth_rows", "true_searchable", "true_passing",
                             "best_true", "true_rel_sum", "true_rel_sq", "true_n",
                             "false_rel_sum", "false_rel_sq", "false_n", "diffuse_rows")}
    seen_rows = set()

    def run_pass(p):
        losses_all = _counterfactual_losses(model, ids, amask, p, C, args, device, edit_fn, rescore,
                                            target_ids,loss_fn=loss_fn)
        acc = []; acc_h = []; nt = 0; red = 0.0; off = 0
        for b, starts in p:
            row = losses_all[off: off + len(starts)]; off += len(starts)
            j = int(row.argmin()); best = float(row[j]); base_b = float(base[b])
            if events is not None:                             # the WHOLE measured field, not just the
                events.setdefault("field", []).append((b, starts, row, base_b))   # winner (ranking credit)
            # rescore re-rolls the whole downstream policy, so generic re-roll luck is common to
            # all candidates: anchor acceptance to the FIELD's median as well as the live baseline.
            anchor = min(base_b, float(row.median())) if rescore is not None else base_b
            if b in plac_best:                                 # placebo anchoring: beat the luckiest junk
                anchor = min(anchor, plac_best[b])
            bar = args.recovery_accept * anchor
            alpha = getattr(args, "accept_alpha", 0.0)
            if alpha and b not in plac_best and len(starts) >= 8:   # v3 sweep regime: field-null
                bar = min(args.recovery_accept * base_b, field_null_bar(row, alpha))
            passing_raw = (row < bar).nonzero().flatten()
            # A-guard (2026-07-24): "if everything helps, nothing helps." A retention failure
            # has a SPECIFIC cause; a diffusely-passing field is broken-reader noise or a
            # multimodal null the gap test cannot see. Floor 6 keeps legitimate multi-cause
            # rows (2 needles straddling chunk boundaries = up to ~5 true positives).
            frac = getattr(args, "accept_max_passing", 0.0)
            diffuse = bool(frac) and len(starts) >= 8 and \
                passing_raw.numel() > max(6, int(frac * len(starts)))
            if diffuse and events is not None:                # per-row export: the confirmation
                events.setdefault("diffuse_rows", set()).add(b)   # credit must not read a guarded
            passing = passing_raw[:0] if diffuse else passing_raw # row as a verified rejection
            multi = getattr(args, "multi_positive_recovery", False)
            chosen = passing if multi else \
                passing.new_tensor([j]) if (best < bar and not diffuse) else passing
            head = passing if multi or getattr(args, "multi_positive_heads", False) else chosen
            # both lists cover the same rows (empty exactly when nothing passes): red counts once
            if chosen.numel():
                acc.extend((b, int(starts[k]), float(row[k])) for k in chosen.tolist())
                acc_h.extend((b, int(starts[k]), float(row[k])) for k in head.tolist())
                red += base_b - best
            truth_b = truth[b][truth[b] >= 0] if truth is not None else None
            true = torch.isin(starts, truth_b) if truth_b is not None and truth_b.numel() else None
            if true is not None:
                nt += bool(chosen.numel() and true[chosen].any())
            if events is not None:
                rel = (base_b - row) / max(base_b, 1e-12)
                first_pass = b not in seen_rows; seen_rows.add(b)
                diag["rows"] += first_pass; diag["searched"] += len(starts)
                diag["diffuse_rows"] += diffuse                # raw counts below: the guard zeroes
                diag["passing"] += len(passing_raw)            # ACCEPTS, not the field's evidence
                diag["secondary"] += max(len(passing_raw) - 1, 0)
                diag["multi_rows"] += len(passing_raw) > 1; diag["positive_rows"] += bool(len(passing_raw))
                if true is not None:
                    diag["truth_rows"] += first_pass; diag["true_searchable"] += int(true.sum())
                    diag["true_passing"] += int(true[passing_raw].sum())
                    diag["best_true"] += bool(len(passing_raw) and true[j])
                    for name, mask in (("true", true), ("false", ~true)):
                        vals = rel[mask]
                        diag[f"{name}_rel_sum"] += float(vals.sum())
                        diag[f"{name}_rel_sq"] += float(vals.square().sum())
                        diag[f"{name}_n"] += len(vals)
        return acc, acc_h, nt, red

    accepted, acc_head, n_true, sum_red = run_pass(plan)
    if getattr(args, "search_fallback", 0) and (filter_feats is not None or propose_fn is not None):
        got = {b for b, _, _ in accepted}                     # examples the filtered pass failed:
        kept = {b: s for b, s in plan}                        # try the remaining candidates too
        rest = []
        for b, starts in full_plan:
            if b in got:
                continue
            comp = starts[~torch.isin(starts, kept.get(b, starts[:0]))]
            if comp.numel():
                rest.append((b, comp))
        if rest:
            a2, h2, t2, r2 = run_pass(rest)
            accepted += a2; acc_head += h2; n_true += t2; sum_red += r2
    if events is not None:
        events["accepted"] = acc_head
        diag.update(accepted_candidates=len(accepted), accepted_rows=len({b for b, _, _ in accepted}))
        events["candidate_diag"] = diag
    return len(fired), accepted, n_true, sum_red


def rescore_fn_hidden(model):
    """Rescoring counterfactual for the hidden arm: warm-start from the edited recorded
    decisions (hiddens computed under that mask), then ONE protected scorer resweep — 'keep c
    and let the policy act with c present'. Credits policy-valuable chunks (e.g. the cue) that
    read-anchored replay structurally cannot. ~2 forwards + 1 head sweep per tile vs replay's 1."""
    def f(ids_rows, mem_rows, protect):
        _, h = forward_parallel(model, ids_rows, mem_rows, return_h=True, need_logits=False)
        return sweep_decisions(model.scorer, h, h.size(1), model.cfg, protect=protect)
    return f


def counterfactual_credit(sel_d, sel_ids, sel_scores, mem, accepted, baseline, C, args, events=None,
                          sel_d_beh=None):
    """Credit the recorded harmful action: keep C* over the exact counterfactual replacement.
    `sel_d_beh` (--scorer-ema-decay): the BEHAVIOR policy's drop softmax — the victim ranking
    (hence the pairwise term's replacement) follows the policy that actually acted; the
    grad-carrying pushes below stay on the ONLINE sel_d/sel_scores. None = online (bit-exact).
    --credit-occ-norm (2026-07-28): the survival push fires once per slate row
    the accepted C* sat in, so one verified event collects ~E pushes — hundreds at a long
    curriculum stage, ~4 at a short one, i.e. credit magnitude per event grows ~linearly with
    context. The flag divides the survival term by |H_i| (that candidate's occurrence count), so
    an event contributes the same TOTAL survival weight at every stage. The pairwise term is NOT
    divided: C* is evicted at most once per trajectory, so it already fires at most once."""
    L = sel_d.new_zeros(())
    credit_p = []; credit_rank = []; credit_margin = []; pair_losses = []; victim_p = []
    realized = occurrences = 0
    temp = getattr(args, "ste_temp", 1.0)
    occ_norm = getattr(args, "credit_occ_norm", False)          # getattr: legacy callers stay bit-exact
    if accepted:                                               # find indices on CPU copies (2 syncs total);
        ids_c = sel_ids.cpu()                                  # the grad-carrying push reads GPU tensors
        d_c = (sel_d if sel_d_beh is None else sel_d_beh).detach().cpu()
        dec_c, base_c = mem.decisions.cpu(), baseline.detach().cpu()
        ranked_c = (ids_c // C).gather(2, d_c.argsort(2, descending=True))
        if sel_scores is not None and sel_scores.shape != sel_d.shape:
            raise ValueError("sel_scores must align with sel_d as [E,B,M+1]")
        rel = [max(0.0, min(1.0, (float(base_c[b]) - best) / max(float(base_c[b]), 1e-12)))
               for b, _, best in accepted]
        advantage_mode = getattr(args, "credit_advantage", "relative")
        by_row = {}
        for i, (b, _, _) in enumerate(accepted):
            by_row.setdefault(b, []).append(i)
        row_adv = {b: max(rel[i] for i in ii) for b, ii in by_row.items()}
        row_scale = len(by_row) / max(sum(row_adv.values()), 1e-12) if advantage_mode == "relative" else 1.0
        weights = []
        for i, (b, _, _) in enumerate(accepted):
            ii = by_row[b]
            denom = sum(rel[k] for k in ii)
            share = rel[i] / denom if advantage_mode == "relative" and denom else 1 / len(ii)
            weights.append(row_scale * row_adv[b] * share if advantage_mode == "relative" else share)
    for (b, cstar, _), weight in zip(accepted, weights if accepted else []):
        hit = ids_c[:, b, :] == cstar
        actual = (dec_c[b] == cstar // C).nonzero().flatten().tolist()
        steps = hit.any(1).nonzero().flatten().tolist()          # H_i: the slate rows C* appears in
        surv_w = weight / len(steps) if occ_norm and steps else weight
        for t in steps:
            idx = int(hit[t].nonzero()[0, 0])
            prob = sel_d[t, b, idx]
            if sel_scores is None:                            # compatibility for external legacy callers
                push = -torch.log1p(-prob.clamp(max=1 - 1e-6))
            else:                                             # stable -log(1-p_drop), even at saturated softmax
                z = -sel_scores[t, b] / temp
                push = torch.logsumexp(z, 0) - torch.logsumexp(
                    torch.cat([z[:idx], z[idx + 1:]]), 0)
            pd = sel_d[t, b].detach(); others = pd.clone(); others[idx] = -1
            credit_p.append(pd[idx]); credit_rank.append((pd > pd[idx]).sum() + 1)
            credit_margin.append(pd[idx] - others.max()); occurrences += 1
            if args.credit_step in ("rerun", "both"):
                L = L + surv_w * push                            # surv_w == weight unless --credit-occ-norm
            if t in actual:
                realized += 1
                if args.credit_step in ("evict", "both"):
                    if sel_scores is None:
                        pair = push
                    else:
                        victim = int(edited_decisions(
                            dec_c[b], ranked_c[:, b], torch.tensor([cstar // C]))[0, t])
                        vidx = int(((ids_c[t, b] // C) == victim).nonzero()[0, 0])
                        pair = F.softplus((sel_scores[t, b, vidx] - sel_scores[t, b, idx])
                                          / temp)
                        pair_losses.append(pair.detach()); victim_p.append(sel_d[t, b, vidx].detach())
                    L = L + weight * pair
    if events is not None:
        events["credit_diag"] = {"occurrences": occurrences, "realized": realized,
                                 "pdrop_sum": float(torch.stack(credit_p).sum()) if credit_p else 0.0,
                                 "rank_sum": float(torch.stack(credit_rank).sum()) if credit_rank else 0.0,
                                 "margin_sum": float(torch.stack(credit_margin).sum()) if credit_margin else 0.0,
                                 "pairwise_sum": float(torch.stack(pair_losses).sum()) if pair_losses else 0.0,
                                 "victim_pdrop_sum": float(torch.stack(victim_p).sum()) if victim_p else 0.0,
                                 "advantage_sum": sum(row_adv.values()) if accepted else 0.0,
                                 "accepted_candidates": len(accepted),
                                 "accepted_rows": len(by_row) if accepted else 0}
    return L


def ranking_credit(sel_scores, sel_ids, mem, field, C, args):
    """Full-slate listwise credit: the search already measures a counterfactual utility for
    EVERY candidate it reruns — `field` rows (b, starts, losses, baseline) — then the
    acceptance path keeps one bit of it. Fit the scorer to the whole measured ordering:
    ListNet cross-entropy between a target built from RELATIVE utilities (each candidate's
    improvement as a fraction of the row's baseline loss, softmaxed at the fixed temperature
    --rank-temp) and the scorer's own scores at each candidate's REALIZED eviction step.
    2026-08-24: NO standardization — the v1 per-row (u-mean)/std rescaling
    made a 0.2%-noise field and a 30%-signal field produce equally sharp targets, confidently
    teaching coin-flip orderings on unservable rows. Raw percentages fix the target sharpness
    (noise -> near-uniform), and each row's loss is additionally WEIGHTED by its best relative
    improvement (clamped to [0,1]) — a row where recovery doesn't help teaches ~nothing, with
    no switches and no task knowledge. Returns (loss_sum, rows_used, candidates_used)."""
    L = sel_scores.new_zeros(())
    rows = cands = 0
    dec_c, ids_c = mem.decisions.cpu(), sel_ids.cpu()
    tr = getattr(args, "rank_temp", 0.1)                       # target temp, relative-improvement units
    ts = getattr(args, "ste_temp", 1.0)                        # student temp, score units
    for b, starts, losses, base_b in field:
        u = base_b - losses                                    # higher = more worth keeping
        if len(starts) < 2 or float(u.max() - u.min()) < 1e-8:
            continue
        steps, idxs, keep = [], [], []
        for k, s in enumerate(starts.tolist()):
            t = (dec_c[b] == s // C).nonzero()                 # the step that evicted this chunk
            if not t.numel():
                continue                                       # pre-fill resident: never evicted
            t = int(t[0, 0])
            jj = (ids_c[t, b] == s).nonzero()
            if not jj.numel():
                continue
            steps.append(t); idxs.append(int(jj[0, 0])); keep.append(k)
        if len(keep) < 2:
            continue
        uk = u[torch.tensor(keep)] / max(abs(base_b), 1e-8)    # relative improvements
        w = float(uk.max().clamp(min=0.0, max=1.0))            # row weight = best improvement:
        if w <= 0:                                             # nothing helped -> the row is silent
            continue
        p = torch.softmax(uk / tr, 0).to(sel_scores.device)
        s_c = sel_scores[torch.tensor(steps, device=sel_scores.device), b,
                         torch.tensor(idxs, device=sel_scores.device)]
        L = L - w * (p * torch.log_softmax(s_c / ts, 0)).sum()
        rows += 1; cands += len(keep)
    return L, rows, cands


def recovery_credit(model, ids, amask, baseline, sel_d, sel_ids, C, args, device, mem, needle_starts=None,
                    filter_feats=None, rescore=None, norm_n=None, events=None, propose_fn=None,
                    anchors=None, placebo_n=0, sel_scores=None, sel_d_beh=None, target_ids=None, *, loss_fn=None):
    """Search plus stable survival/pairwise credit on the recorded sampled eviction.

    `evict`: prefer C* over the exact victim substituted by the verified counterfactual.
    `rerun`: lower C*'s cumulative drop hazard wherever it was resident.
    `both`: sum the two. Relative counterfactual improvements are mean-one normalized.
    `sel_d_beh` (--scorer-ema-decay): the BEHAVIOR (EMA target) policy's drop softmax — the
    mask-edit counterfactuals and the credit's victim ranking follow it; grads stay online.
    """
    L = sel_d.new_zeros(())
    if sel_d.shape[0] == 0:                                    # E == 0: nothing was evicted, nothing to search.
        if events is not None:                                 # Still emit the FULL diagnostics contract — the
            events.setdefault("accepted", [])                  # flush's hm reads credit_diag keys directly, and a
            events.setdefault("plan", [])                      # short-sequence curriculum stage hits this on its
            counterfactual_credit(sel_d, sel_ids, sel_scores,  # very first flush (alias M=16: T <= M+w until
                                  mem, [], baseline, C, args, events, sel_d_beh)   # ~144 tokens). Zeroed via the
        return L, 0, 0, 0.0, 0                                 # same function that fills them, so keys cannot drift.
    baseline = _recovery_baseline(model, ids, amask, baseline, mem, target_ids,loss_fn=loss_fn)
    with reader_eval(model):
        nt, accepted, n_true, sum_red = recovery_search(model, ids, amask, baseline, mem, C, args, device,
                                                       mask_edit_fn(model, mem,
                                                                    sel_d if sel_d_beh is None else sel_d_beh,
                                                                    sel_ids), needle_starts,
                                                       filter_feats=filter_feats, rescore=rescore,
                                                       events=events, propose_fn=propose_fn, anchors=anchors,
                                                       placebo_n=placebo_n, target_ids=target_ids,loss_fn=loss_fn)
    L = counterfactual_credit(sel_d, sel_ids, sel_scores, mem, accepted, baseline, C, args, events, sel_d_beh)
    rw = getattr(args, "rank_weight", 0.0)
    if rw and sel_scores is not None and events is not None and events.get("field"):
        Lr, r_rows, r_cands = ranking_credit(sel_scores, sel_ids, mem, events["field"], C, args)
        L = L + rw * Lr
        events.setdefault("credit_diag", {}).update(rank_rows=r_rows, rank_cands=r_cands,
                                                    rank_loss_sum=float(Lr.detach()))
    # Per-example normalization keeps the configured recovery weight invariant to batch size.
    return L / (norm_n or ids.size(0)), nt, len({b for b, _, _ in accepted}), sum_red, n_true


def self_nll(logits, amask):
    """Label-free confidence loss: mean -log p of the model's OWN argmax over answer positions,
    [B]. The inference-time stand-in for the labeled answer loss (no targets consulted)."""
    lp = logits[:, :-1].log_softmax(-1)
    conf = lp.max(-1).values                                   # log-prob of the argmax token
    m = amask[:, 1:]
    return -(conf * m).sum(1) / m.sum(1).clamp(min=1)


@torch.no_grad()
def infer_with_recovery(model, ids, amask, mem, C, args, device, edit_fn):
    """Inference-time recovery (label-free): trigger on low self-confidence, run the same
    mask-edit counterfactual search, and RE-ADMIT the winning chunk — the returned logits for a
    recovered example come from the edited trajectory, making eviction literally reversible at
    deployment (compute traded for reversibility). No cap: every triggered example searches.
    Teacher-forced form (amask marks answer positions); generative use plugs in generated ids.
    This is the k=all vertex of the self-heal k-knob — the FINDABILITY CEILING, at one
    counterfactual forward per evicted chunk; `infer_with_heads` below is the same interface with
    both trained heads in the loop instead of the exhaustive search.
    Returns (logits, n_fired, n_readmitted)."""
    logits = forward_parallel(model, ids, mem)
    trigger = args.infer_trigger if args.infer_trigger is not None else args.recovery_trigger
    base = self_nll(logits, amask).cpu()
    fired = (base > trigger).nonzero().flatten().tolist()
    plan = _candidate_plan(fired, amask, mem, C, model.cfg.window_chunks)
    if not plan:
        return logits, len(fired), 0
    best, kept = {}, {}                                        # one running winner per triggered example
    for bs, _, ids_r, amask_r, mem_r in _counterfactual_tiles(
            ids, amask, plan, C, device, edit_fn, args.search_rows):
        lg = forward_parallel(model, ids_r, mem_r)
        for j, (b, nll) in enumerate(zip(bs.tolist(), self_nll(lg, amask_r).cpu().tolist())):
            if b not in best or nll < best[b]:                  # strict <: torch.argmin keeps the first tie
                best[b], kept[b] = nll, lg[j].clone()
    n_readmit = 0
    for b, _ in plan:
        if best[b] < args.recovery_accept * float(base[b]):
            logits[b] = kept[b]                                # answer under the re-admitted chunk's memory
            n_readmit += 1
    return logits, len(fired), n_readmit


def token_edit_fn(model, scorer, feats, mem, C):
    """mask_edit_fn for the token/semi arm: the drop softmax comes from the EXTERNAL TokenScorer
    on token embeddings (the hidden arm's equivalent is inlined in evaluate_recovered), built
    exactly as token_step records it — same standardization, same permute — so both deployment
    entry points readmit through the very memberships training's counterfactuals used."""
    scores = batched_scorer(scorer, feats, mem, model.cfg)
    if model.cfg.score_norm:
        scores = standardize_scores(scores)
    d = torch.softmax(-scores / model.cfg.ste_temp, dim=-1)
    return mask_edit_fn(model, mem, d.permute(1, 0, 2), (mem.cands * C).permute(1, 0, 2))


@torch.no_grad()
def infer_with_heads(model, scorer, rheads, ids, amask, mem, C, args, device,
                     store=None, fit=None, topk=1, verify=True):
    """HEAD-DRIVEN deployment retrieval: the executable self-heal k-knob.
    Contrast `infer_with_recovery` above — that path is the
    k=all ceiling: a self-NLL trigger plus one counterfactual forward per evicted chunk. Here the
    two TRAINED heads decide instead, so retrieval costs O(topk) forwards regardless of context:
      (1) the TRIGGER head decides WHETHER to retrieve, through the Platt calibration persisted
          at training (needle_task.retrieval.save_calibration/load_calibration -> `fit`) — not
          self-NLL, and not an uncalibrated logit;
      (2) the QUERY head produces a SEARCH VECTOR from the conditioned rep at its own anchor,
          and `retrieval_cosine` against the summary store picks the chunk(s) — no counterfactual
          reruns over candidates, no labels, one d_r matvec per fired row.
    Retrievable set = `chunk_visibility`'s evicted mask at the ANCHOR's chunk step (produced
    before the window, not resident there) — the identical definition behind the trigger's own
    store-margin feature.
    topk: k of the k-knob. k == 0 short-circuits to plain bounded-memory SSA — no store, no head
    call, no extra forward — so the compact vertex costs exactly nothing. k >= 1 takes the query
    head's top-k, readmits each through `mask_edit_fn` (training's counterfactual machinery, so
    the readmitted membership is the one credit was measured under) and keeps the best by
    self-NLL.
    verify: with no ground truth at inference, a wrong retrieval must not be allowed to make the
    output WORSE — so the readmitted row is kept only if self_nll on the answer span improves,
    otherwise that row reverts to step 1's logits. The label-free guard; it costs no extra
    forward (the candidate forwards are needed to rank anyway).
    Teacher-forced form (amask marks the answer span), as infer_with_recovery.
    Returns (logits, n_fired, n_readmitted, diag)."""
    logits = forward_parallel(model, ids, mem)
    diag = {"rows": ids.size(0), "fired": 0, "readmitted": 0, "reverted": 0, "no_candidates": 0,
            "store": None, "cos_mean": float("nan"), "nll_delta": float("nan"), "uncalibrated": False}
    if topk <= 0:
        return logits, 0, 0, diag                              # k = 0: the bounded-memory vertex
    feats = frozen_features(model, ids, "tokens")               # store + reps: exactly the flush's
    _, h = forward_parallel(model, ids, mem, return_h=True,     # inputs (token embeddings are
                            need_logits=False, embeddings=feats.flatten(1, 2))   # mask-free)
    if store is None:
        store = rheads.summaries(summary_vectors(args.summary_source, scorer, feats, h))
    diag["store"] = tuple(store.shape)
    z = position_reps(rheads, store, h, mem)
    pm, _ = failure_inputs(logits, ids, amask)                  # predicting positions (never one
    g, anchors = nominate(rheads, trigger_features(              # that consumed the token it
        rheads, z, store, mem, model.cfg.window_chunks), pm)     # predicts — decode-order safe)
    if fit is not None:
        fire = platt_prob(fit, g) > args.infer_fire_p
    else:                                                      # no persisted fit: the logit's
        thr = getattr(args, "infer_trigger", None)             # scale is arbitrary, so this
        diag["uncalibrated"] = True                            # threshold is a GUESS, flagged
        fire = g > (0.0 if thr is None else thr)               # as such rather than dressed up
    rows = fire.nonzero().flatten().tolist()
    diag["fired"] = len(rows)
    if not rows:
        return logits, 0, 0, diag
    Tc, w = store.size(1), model.cfg.window_chunks
    ev, _ = chunk_visibility(mem, Tc, w)                        # [B, T, Tc] evicted-at-step
    idx = torch.arange(ids.size(0), device=ids.device)
    kc = (anchors // C).clamp(max=mem.residents.size(1) - 1)    # the anchor's chunk step
    cand = ev[idx, kc]
    # chunk_visibility's produced-before-the-window bound (j <= t - w) is the trigger FEATURE's;
    # the selector needs one step stricter (j < t - w), exactly _candidate_plan_at's, because
    # chunk t-w is admitted AT step t: it is still window-visible there AND has no eviction event
    # for mask_edit_fn to undo. Same reason the training search never offers it.
    cand = cand & (torch.arange(Tc, device=ids.device)[None] < (kc - w)[:, None])
    cos = retrieval_cosine(store, rheads.query(z[idx, anchors])).masked_fill(~cand, float("-inf"))
    cos, ncand = cos.cpu(), cand.sum(1).cpu()                  # two transfers total: the per-row
    plan = []                                                  # top-k below stays CPU-local
    for b in rows:
        if int(ncand[b]) == 0:                                 # everything the row could want is
            diag["no_candidates"] += 1                         # still visible: nothing to fetch
            continue
        plan.append((b, cos[b].topk(min(topk, int(ncand[b]))).indices * C))
    if not plan:
        return logits, len(rows), 0, diag
    base = self_nll(logits, amask).cpu()                       # step-1 confidence, before any edit
    edit_fn = token_edit_fn(model, scorer, feats, mem, C)
    best = {}                                                  # row -> (self-NLL, logits, chunk)
    for bs, ss, ids_r, amask_r, mem_r in _counterfactual_tiles(
            ids, amask, plan, C, device, edit_fn, args.search_rows):
        lg = forward_parallel(model, ids_r, mem_r)
        for j, (b, nll) in enumerate(zip(bs.tolist(), self_nll(lg, amask_r).cpu().tolist())):
            if b not in best or nll < best[b][0]:              # strict <: keep the first tie
                best[b] = (nll, lg[j].clone(), int(ss[j]) // C)
    acc_cos, acc_d = [], []
    for b, (nll, lg, chunk) in best.items():
        if verify and nll >= float(base[b]):
            diag["reverted"] += 1                              # the pick made it worse: revert
            continue
        logits[b] = lg                                         # answer under the readmitted memory
        acc_cos.append(float(cos[b, chunk])); acc_d.append(float(base[b]) - nll)
    diag["readmitted"] = len(acc_cos)
    if acc_cos:
        diag["cos_mean"] = sum(acc_cos) / len(acc_cos)
        diag["nll_delta"] = sum(acc_d) / len(acc_d)
    return logits, len(rows), len(acc_cos), diag


def evaluate_recovered(model, loader, device, mask_fn, args):
    """`evaluate`, but with inference-time recovery applied (hidden arm: the eval-time drop
    softmax supplies the mask-edit victim ranking). Labels are used for METRICS only — the
    trigger/search/acceptance are label-free (self-confidence)."""
    C = model.cfg.chunk_size
    model.eval()
    tot_loss = tot_tok = correct = exact = count = nb = fired = readmit = 0
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device); amask = batch["answer_mask"].to(device)
            mem = mask_fn(ids)
            _, h = forward_parallel(model, ids, mem, return_h=True, need_logits=False)
            d = torch.softmax(-batched_scorer(model.scorer, h, mem, model.cfg) / model.cfg.ste_temp, -1)
            edit_fn = mask_edit_fn(model, mem, d.permute(1, 0, 2), (mem.cands * C).permute(1, 0, 2))
            logits, nf, nr = infer_with_recovery(model, ids, amask, mem, C, args, device, edit_fn)
            fired += nf; readmit += nr
            targets = answer_targets(batch, ids)
            per_ex = per_example_answer_loss(logits, targets, amask)
            preds, tgt, m = logits[:, :-1].argmax(-1), targets[:, 1:], amask[:, 1:]
            tot_loss += per_ex.mean().item(); tot_tok += m.sum().item()
            correct += ((preds == tgt) & m).sum().item()
            exact += sum(bool(torch.equal(preds[i][m[i]], tgt[i][m[i]])) for i in range(len(preds)))
            count += len(preds); nb += 1
    model.train()
    return {"loss": tot_loss / max(nb, 1), "token_acc": correct / max(tot_tok, 1),
            "exact": exact / max(count, 1), "fired_rate": fired / max(count, 1),
            "readmit_rate": readmit / max(count, 1)}


def answer_prediction_rows(amask):
    """Padded causal query rows and validity mask for the tokens selected by answer_mask."""
    B, L = amask.shape
    counts = amask.sum(1); A = int(counts.max())
    if A == 0:
        raise ValueError("attention distillation needs at least one answer token")
    pos = torch.arange(L, device=amask.device).expand(B, L).masked_fill(~amask, L)
    rows = pos.sort(1).values[:, :A] - 1
    valid = torch.arange(A, device=amask.device)[None] < counts[:, None]
    if bool((rows[valid] < 0).any()):
        raise ValueError("answer tokens must have a preceding autoregressive prediction row")
    return rows.clamp(min=0), valid


def answer_attention_mass(twin, ids, amask, C):
    """Per-chunk mass from queries that PREDICT answer tokens -> [B, T]. Pre-hooks grab each
    layer's input and q/k are recomputed only for rows answer_position-1, so the teacher never
    sees the answer token it is supervising and no LxL matrix is built. Mass at/after the first
    prediction-row chunk is zeroed because only past-context chunks can be retained."""
    from needle_task.transformer import rotate_half
    B, L = ids.shape
    rows, row_valid = answer_prediction_rows(amask)
    Tn = (L + C - 1) // C
    if not bool((rows[:, 0] // C).any()):                       # lm_text starts at token 1, so the
        return torch.zeros(B, Tn, device=ids.device)            # final mask below zeros every chunk
    xs = []
    hooks = [blk.attn.register_forward_pre_hook(lambda mod, a: xs.append(a[0])) for blk in twin.blocks]
    with torch.no_grad():
        twin(ids)
        for hk in hooks:
            hk.remove()
        A = rows.size(1)
        mass = torch.zeros(B, Tn, device=ids.device)
        key_idx = torch.arange(L, device=ids.device)
        for blk, x in zip(twin.blocks, xs):
            at = blk.attn
            q, k, _ = at.qkv(x).view(B, L, 3, at.n_heads, at.head_dim).unbind(2)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            cos, sin = at.rope(L, x.device, q.dtype)
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            qa = q.gather(2, rows[:, None, :, None].expand(B, at.n_heads, A, at.head_dim))
            logit = qa @ k.transpose(-1, -2) / at.head_dim ** 0.5                    # [B, H, A, L]
            logit = logit.masked_fill(key_idx[None, None, None] > rows[:, None, :, None], float("-inf"))
            probs = (logit.softmax(-1) * row_valid[:, None, :, None]).sum((1, 2))    # [B, L]
            mass += F.pad(probs, (0, Tn * C - L)).view(B, Tn, C).sum(-1)
        mass = mass.masked_fill(torch.arange(Tn, device=ids.device)[None] >= (rows[:, :1] // C), 0.0)
    return mass


def distill_step(model, twin, twin_opt, ids, amask, C, args, scorer=None, feats=None, target_ids=None):
    """Transient-twin initialization: a from-scratch full-attention twin trains on the same
    early-stage batch, then its causal answer-prediction attention ranks chunks for SSA. The twin
    is discarded after the configured initial curriculum stages; it is neither pretrained nor
    needed at deployment. Returns (loss, logits, twin_loss)."""
    tl = twin(ids, grad_checkpoint=args.grad_checkpoint)
    targets = ids if target_ids is None else target_ids
    tloss = per_example_answer_loss(tl, targets, amask).mean()
    twin_opt.zero_grad(set_to_none=True); tloss.backward(); twin_opt.step()

    mass = answer_attention_mass(twin, ids, amask, C)
    keeps = mass.topk(min(model.cfg.mem_chunks, mass.size(1)), dim=1).indices * C    # [B, <=M] chunk starts
    # (contexts shorter than memory keep every chunk: replay yields no evictions, distill skips)
    mem = replay(ids.size(0), mass.size(1), model.cfg, ids.device, decide_oracle(keeps, C))
    out = forward_parallel(model, ids, mem, return_h=feats is None,
                           grad_checkpoint=args.grad_checkpoint,
                           embeddings=feats.flatten(1, 2) if feats is not None else None)
    logits, feats_use = out if feats is None else (out, feats)
    loss = per_example_answer_loss(logits, targets, amask).mean()
    if mem.E:                          # E can be 0 (everything fits in memory+window — assoc's
        score_fn = scorer or model.scorer
        sc = (checkpointed_batched_scorer(score_fn, feats_use, mem, model.cfg)
              if args.grad_checkpoint else batched_scorer(score_fn, feats_use, mem, model.cfg))
        b = torch.arange(ids.size(0), device=ids.device)[:, None, None]              # first stage
        target = torch.softmax(mass[b, mem.cands] / args.distill_temp, -1)           # [B, E, M+1]
        dloss = F.kl_div(torch.log_softmax(sc / model.cfg.ste_temp, -1), target, reduction="batchmean")
        loss = loss + args.distill_weight * dloss
    return loss, logits, float(tloss.detach())


def peak_mem_gb(device) -> float:
    """Peak CUDA memory (GB) since the last reset; resets the counter. 0 off-CUDA."""
    if device.type == "cuda":
        gb = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
        return gb
    return 0.0


def cur_mem_gb(device) -> float:
    """Currently allocated CUDA memory (GB): params + grads + optimizer state + live tensors."""
    return torch.cuda.memory_allocated() / 2**30 if device.type == "cuda" else 0.0


def warmup_loss(model, batch, ids, amask, C, device, grad_checkpoint=False, target_ids=None):
    """Oracle-warmup step shared by every trainer/arm: force-keep the needle, train the read path.
    Returns (loss, logits) so callers can log train-side accuracy."""
    ok = oracle_keep_from_spans(batch["needle_spans"], C, device)
    logits = oracle_forward(model, ids, ok, grad_checkpoint)
    return per_example_answer_loss(logits, ids if target_ids is None else target_ids, amask).mean(), logits


@torch.no_grad()
def evaluate(model, loader, device, mask_fn, oracle=False, null_id=None):
    """Teacher-forced val metrics under mask_fn(ids) -> Membership (shared across trainers so the
    metric definition can never drift between the re-scoring and frozen arms).
    oracle=True: force-keep the labelled needle chunks instead (the --oracle-membership
    diagnostic ceiling — what the reader scores when selection is perfect).
    null_id: target id excluded from token_acc_live (khop's '~' dead-walk targets — the source
    paper's metric excludes them); None leaves token_acc_live == token_acc."""
    model.eval()
    tot_loss = tot_tok = correct = exact = count = nb = live_tok = live_correct = 0
    for batch in loader:
        ids = batch["input_ids"].to(device); amask = batch["answer_mask"].to(device)
        if oracle:
            logits = oracle_forward(model, ids,
                                    oracle_keep_from_spans(batch["needle_spans"], model.cfg.chunk_size, device))
        else:
            mem = mask_fn(ids)
            logits = forward_parallel(model, ids, mem)
        targets = answer_targets(batch, ids)
        per_ex = per_example_answer_loss(logits, targets, amask)
        preds, tgt, m = logits[:, :-1].argmax(-1), targets[:, 1:], amask[:, 1:]
        tot_loss += per_ex.mean().item(); tot_tok += m.sum().item()
        correct += ((preds == tgt) & m).sum().item()
        lm = m if null_id is None else m & (tgt != null_id)
        live_tok += lm.sum().item(); live_correct += ((preds == tgt) & lm).sum().item()
        exact += sum(bool(torch.equal(preds[i][m[i]], tgt[i][m[i]])) for i in range(len(preds)))
        count += len(preds); nb += 1
    model.train()
    return {"loss": tot_loss / max(nb, 1), "token_acc": correct / max(tot_tok, 1), "exact": exact / max(count, 1),
            "token_acc_live": live_correct / max(live_tok, 1)}


@torch.no_grad()
def evaluate_generation(model, dataset, tokenizer, device, examples, mask_fn, oracle=False,
                        stats=None):
    """Greedy autoregressive exact match on validation prefixes for any configured task (scored by
    needle_task.train.answer_matches, so set-answer tasks compare multisets).
    The mask is computed once on the prompt and REUSED across decode steps: membership rows
    depend only on complete chunks, so appending tokens can never change them (causality) —
    re-deriving happens only when a step opens a new chunk (at most once per C tokens,
    typically 0-1 times per answer), not per token. Full-prefix forwards remain (no
    incremental KV cache yet), so decode timings compare implementations, not optimal
    inference.
    oracle=True (--oracle-membership): membership is the force-keep mask from each item's
    needle_spans instead of mask_fn — generation then measures the reader with selection made
    perfect, matching evaluate(oracle=True). Wired 2026-08-03: until then oracle runs generated
    under the learned scorer they never trained, so their generation_exact read ~0."""
    model.eval()
    if atomic_mqar(dataset.cfg):
        def forward(ids, items):
            return (oracle_forward(model, ids, oracle_keep_from_spans(
                [x["needle_spans"] for x in items], model.cfg.chunk_size, device)) if oracle
                else forward_parallel(model, ids, mask_fn(ids)))
        result = query_evaluation(dataset, examples, device, forward, stats)
        model.train()
        return result
    correct = 0; total = min(examples, len(dataset)); groups = {}
    for i in range(total):
        item = dataset[i]
        groups.setdefault((item["answer_start"], len(item["answer"])), []).append(item)
    for items in groups.values():
        ids = torch.stack([x["input_ids"][:x["answer_start"]] for x in items]).to(device)
        if oracle:                                    # spans live in the prompt, so the keep-set is
            ok = oracle_keep_from_spans([x["needle_spans"] for x in items],   # fixed across decode
                                        model.cfg.chunk_size, device)
            for r_ in ok:                             # unique protected CHUNKS per row must fit the
                assert len({int(s) // model.cfg.chunk_size for s in r_[r_ >= 0].tolist()}) \
                    <= live_mem(model.cfg), \
                    "oracle ceiling: a row protects more chunks than LIVE memory holds (M minus " \
                    "any --evict-delay tail) — the force-keep would silently evict a needle " \
                    "(2026-08-03 audit)"
            mk = lambda cur, ok=ok: replay(cur.size(0), n_chunks(cur.size(1), model.cfg.chunk_size),
                                           model.cfg, device, decide_oracle(ok, model.cfg.chunk_size))
        else:                                         # local name: rebinding the mask_fn PARAMETER
            mk = mask_fn                              # inside the loop is a stale-closure trap
        mem = mk(ids)
        for _ in items[0]["answer"]:
            logits = forward_parallel(model, ids, mem)
            ids = torch.cat([ids, logits[:, -1].argmax(-1, keepdim=True)], 1)
            if n_chunks(ids.size(1), model.cfg.chunk_size) > mem.residents.size(1):
                mem = mk(ids)                         # new chunk opened: one new decision exists
        for row, item in zip(ids[:, -len(items[0]["answer"]):], items):
            dec = tokenizer.decode(row.tolist())
            correct += answer_matches(dataset.cfg.task, dec, item["answer"])
            if stats is not None:                     # per-POSITION accuracy (the native metric for
                stats["pos_hit"] = stats.get("pos_hit", 0) + sum(a == b for a, b in zip(dec, item["answer"]))
                stats["pos_n"] = stats.get("pos_n", 0) + len(item["answer"])   # per-position tasks like khop)
                # the khop paper EXCLUDES null (dead-walk ~) targets (2402.09268 App. C.1) -- live-only:
                stats["live_hit"] = stats.get("live_hit", 0) + sum(a == b for a, b in zip(dec, item["answer"]) if b != "~")
                stats["live_n"] = stats.get("live_n", 0) + sum(b != "~" for b in item["answer"])
    model.train()
    return correct / max(total, 1)


@torch.no_grad()
def needle_locality(model, dataset, device, examples, mask_fn, oracle=False):
    """grpo_train.evaluate_needle_locality on the parallel substrate, one batched pass:
    residents[:, kstar] is exactly the memory the answer chunk reads (trailing pads are causal-safe).
    mask_fn(ids) -> Membership supplies the policy under audit (shared across trainers).
    oracle=True evaluates under the force-keep mask instead — during warmup, acc_memory under
    it is the read-path quality curve (needle_memory ~1 by construction).
    needle_memory/window/lost are per-CHARACTER shares of the queried statement (a 16-character
    statement spans 2-3 chunks, so keeping only its value chunk scores ~0.5). The hop metrics are
    per EXAMPLE (2026-09-15, needle_task.lossy_retention): needle_hop0 = a statement chunk is
    readable at the query step (resident or window); hop k = reachable through k retained chunks
    processed while the needle was readable; acc_hop* = whole-answer exact at that level."""
    model.eval()
    C, w = model.cfg.chunk_size, model.cfg.window_chunks
    items = [dataset[i] for i in range(min(examples, len(dataset)))]
    batch = collate_examples(items, pad_id=model.cfg.pad_id)
    ids = batch["input_ids"].to(device)
    targets = answer_targets(batch, ids)
    if oracle:
        ok = oracle_keep_from_spans(batch["needle_spans"], C, device)
        mem = replay(ids.size(0), n_chunks(ids.size(1), C), model.cfg, device, decide_oracle(ok, C))
    else:
        mem = mask_fn(ids)
    logits = forward_parallel(model, ids, mem)
    preds = logits[:, :-1].argmax(-1)
    size = {"memory": 0, "window": 0, "lost": 0}
    answer_size = {"memory": 0, "window": 0, "lost": 0}
    hit = {"memory": 0, "window": 0, "lost": 0}; n = 0
    levels = ("hop0", "hop1", "hop2", "hop3plus", "beyond")
    hops = {k: 0 for k in levels}; hop_hit = {k: 0 for k in levels}
    residents_cpu, valid_cpu, T = mem.residents.cpu(), mem.valid.cpu(), mem.residents.size(1)
    for i, item in enumerate(items):
        a = item["answer_start"]
        kstar = min((a - 1) // C, mem.residents.size(1) - 1)
        chunks = {min((s + k) // C, T - 1) for _, s, ln in needle_queries(item) for k in range(ln)}
        level = hop_level(residents_cpu[i], valid_cpu, w, chunks, kstar, 6)
        key = f"hop{level}" if level <= 2 else ("hop3plus" if level <= 6 else "beyond")
        hops[key] += 1
        positions = [p for p in item["answer_mask"].nonzero().flatten().tolist() if 0 < p < ids.size(1)]
        hop_hit[key] += int(all(preds[i, p - 1].item() == targets[i, p].item() for p in positions))
        mem_starts = set((mem.residents[i, kstar][mem.valid[kstar]] * C).tolist())
        def bucket(start, k):
            j = (start + k) // C
            return "window" if j >= kstar - w else ("memory" if j * C in mem_starts else "lost")

        for ap, start, length in needle_queries(item):
            kstar = min((ap - 1) // C, mem.residents.size(1) - 1)
            mem_starts = set((mem.residents[i, kstar][mem.valid[kstar]] * C).tolist())
            for k in range(length):
                size[bucket(start, k)] += 1; n += 1
        for ap, src in answer_sources(item):
            if "answer_source_map" in item:
                kstar = min((ap - 1) // C, mem.residents.size(1) - 1)
                mem_starts = set((mem.residents[i, kstar][mem.valid[kstar]] * C).tolist())
            b = bucket(src, 0); answer_size[b] += 1
            if 0 < ap < item["input_ids"].size(0):
                hit[b] += int(preds[i, ap - 1].item() == targets[i, ap].item())
    model.train()
    return {**{f"needle_{b}": size[b] / max(n, 1) for b in size},
            **{f"acc_{b}": hit[b] / max(answer_size[b], 1) for b in size},
            **{f"needle_{k}": hops[k] / max(len(items), 1) for k in levels},
            **{f"acc_{k}": hop_hit[k] / max(hops[k], 1) for k in levels}}


@torch.no_grad()
def probe_sequential(model, dataset, device, examples, iters, sweep="jacobi"):
    """Audit mask^t against the sequential forward on a few examples: decision agreement + logit gap."""
    if examples <= 0:
        return {}
    model.eval()
    items = [dataset[i] for i in range(min(examples, len(dataset)))]
    ids = collate_examples(items, pad_id=model.cfg.pad_id)["input_ids"].to(device)
    logits_seq, sel_d, sel_ids = model(ids, return_select=True)
    mem, _ = solve_mask(model, ids, iters, sweep=sweep)
    logits_par = forward_parallel(model, ids, mem)
    agree = 1.0
    if sel_d.shape[0] > 0:
        drop = sel_d.argmax(-1)
        dec_seq = (sel_ids.gather(-1, drop[..., None]).squeeze(-1) // model.cfg.chunk_size).permute(1, 0)
        agree = (mem.decisions == dec_seq).float().mean().item()
    model.train()
    return {"probe/mask_agreement": agree, "probe/logit_maxdiff": (logits_par - logits_seq).abs().max().item()}


def main():
    args = parse_args()
    assert args.dropout == 0.0, "parallel training requires dropout=0 (sequential-equivalence)"
    cfg = DataConfig(task=args.task, haystack=args.haystack, train_examples=args.train_examples,
                     context_length=parse_range(args.context_length), num_needles=parse_range(args.num_needles),
                     needle_length=parse_range(args.needle_length), max_seq_len=args.max_seq_len,
                     payload_vocab_size=args.payload_vocab_size, seed=args.seed, **assoc_recall_kwargs(args))
    if max_example_len(cfg) > cfg.max_seq_len:
        raise ValueError(f"max example length {max_example_len(cfg)} exceeds max_seq_len {cfg.max_seq_len}")
    tok = CharTokenizer(cfg)
    if atomic_mqar(cfg):
        raise ValueError("Atomic MQAR uses the default experiments/token_train.py or needle_task.train; this hidden-scorer trainer is legacy")
    datasets = {s: NeedleDataset(cfg, s, tok) for s in ("train", "val")}

    random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = choose_device(args.device)

    mk = model_config(args, tok.vocab_size)
    model = build_ssa_model(pad_id=tok.pad_id, score_ema=args.score_ema, **mk).to(device)
    if min(args.locality_examples, args.generation_examples) < 1:
        raise ValueError("retention and generation metrics require at least one validation example")
    C = model.cfg.chunk_size
    head_params = num_parameters(model.scorer) + model.seg.numel()
    backbone_params = num_parameters(model) - head_params
    if args.max_head_frac and head_params > args.max_head_frac * backbone_params:
        raise ValueError(f"selection head is {head_params / backbone_params:.1%} of backbone, above "
                         f"--max-head-frac {args.max_head_frac:.1%}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.no_flex:
        import needle_task.ssa_parallel as _sp
        _sp.FLEX_ENABLED = False
    flex_on = (device.type == "cuda" and args.position_mode == "original"
               and args.ste == "coupled-noread" and not args.no_flex)
    train_loader = make_loader(datasets["train"], tok.pad_id, args.batch_size, True, args.seed)
    val_loader = make_loader(datasets["val"], tok.pad_id, args.batch_size, False, args.seed + 1)
    print(f"[parallel] device={device} backbone={backbone_params:,} head={head_params:,} "
          f"head/backbone={head_params / backbone_params:.1%} C={C} M={model.cfg.mem_chunks} "
          f"w={model.cfg.window_chunks} iters={args.iters} "
          f"ste={args.ste} attention={'flex' if flex_on else 'fallback'} "
          f"credit_step={args.credit_step} oracle_warmup={args.oracle_warmup}")

    with wandb_context(args, cfg, mk, num_parameters(model)) as run:
        if run is not None:
            run.define_metric("global_step"); run.define_metric("*", step_metric="global_step")
        step = 0
        stop_hits = 0
        groups, gstate = noise_groups(model), {}
        cur = None
        val_ds = datasets["val"]
        n_train = len(datasets["train"])
        rescore = rescore_fn_hidden(model) if args.recovery_rescore else None
        use_filter = bool(args.search_topk or args.search_first or args.search_spread)
        if args.curriculum:
            cur = Curriculum.for_task(cfg, C, model.cfg.mem_chunks,
                                      model.cfg.window_chunks, args.stage_gate, args.stage_max_epochs)
            train_loader, val_loader, val_ds = stage_loaders(cfg, cur.overrides, 0, tok, args.batch_size, args.seed)
            print(f"curriculum stages: {cur.summary}")
        twin = twin_opt = None
        n_distill = 0
        if args.distill_frac > 0:
            assert args.curriculum, "--distill-frac warms up the first curriculum stages; needs --curriculum"
            from needle_task.model import build_model
            twin = build_model(pad_id=tok.pad_id, **mk).to(device)
            twin_opt = torch.optim.AdamW(twin.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            n_distill = math.ceil(args.distill_frac * len(cur.lens))
            print(f"distill warmup: stages 0..{n_distill - 1} of {len(cur.lens)} (pure distillation, no search)")
        for epoch in range(1, args.epochs + 1):
            distill_on = twin is not None and cur.stage < n_distill
            rec_on = (args.curriculum or epoch > args.recovery_warmup) and not distill_on
            model.train()
            ep_trig = ep_rec = ep_true = 0; ep_red = 0.0
            ep_loss = 0.0; tr_counts = [0, 0, 0, 0]     # answer tokens correct/total, exact, examples
            drift_first = []; drift_last = []; iters_used = []
            t0 = time.time(); ep_tokens = 0
            bar = tqdm(train_loader, desc=f"ep{epoch} {'rec' if rec_on else 'warmup'}", leave=False)
            for batch in bar:
                ids = batch["input_ids"].to(device); amask = batch["answer_mask"].to(device)
                ep_tokens += ids.numel()
                if args.noise_every and not distill_on and (step + 1) % args.noise_every == 0 and ids.size(0) >= 2:
                    def gn_half(s):                            # the arm's full training loss on one half of the batch
                        if not rec_on and args.oracle_warmup:
                            return warmup_loss(model, {"needle_spans": batch["needle_spans"][s]}, ids[s], amask[s], C,
                                               device, args.grad_checkpoint)[0]
                        m2, _ = solve_mask(model, ids[s], args.iters, sweep=args.sweep)
                        lg, sd, si_, ss = training_pass(
                            model, ids[s], m2, ste=args.ste, grad_checkpoint=args.grad_checkpoint,
                            return_scores=True)
                        pe = per_example_answer_loss(lg, ids[s], amask[s])
                        loss_h = pe.mean()
                        if rec_on:                             # mean-normalized + frac-capped credit: probe-valid
                            ff2 = candidate_features(model, ids[s], lg, amask[s]) if use_filter else None
                            loss_h = loss_h + args.recovery_weight * recovery_credit(
                                model, ids[s], amask[s], pe.detach(), sd, si_, C, args, device, m2,
                                filter_feats=ff2, rescore=rescore, sel_scores=ss)[0]
                        return loss_h
                    hh = ids.size(0) // 2
                    gn = grad_noise_probe(tuple((lambda s=s: gn_half(s)) for s in (slice(0, hh), slice(hh, 2 * hh))),
                                          hh, groups, gstate)
                    if run is not None:
                        run.log({"global_step": step + 1, **gn})
                if distill_on:
                    loss, logits, _ = distill_step(model, twin, twin_opt, ids, amask, C, args)
                elif not rec_on and args.oracle_warmup:
                    loss, logits = warmup_loss(model, batch, ids, amask, C, device, args.grad_checkpoint)
                else:
                    mem, drifts = solve_mask(model, ids, args.iters, sweep=args.sweep)
                    if drifts:
                        drift_first.append(drifts[0]); drift_last.append(drifts[-1]); iters_used.append(len(drifts))
                    logits, sel_d, sel_ids, sel_scores = training_pass(
                        model, ids, mem, ste=args.ste, grad_checkpoint=args.grad_checkpoint,
                        return_scores=True)
                    per_ex = per_example_answer_loss(logits, ids, amask)
                    loss = per_ex.mean()
                    if rec_on:                                 # recovery lives on the SAME mask/trajectory as training
                        truth = oracle_keep_from_spans(batch["needle_spans"], C, device)
                        ff = candidate_features(model, ids, logits, amask) if use_filter else None
                        L_rec, nt, nr, red, ntrue = recovery_credit(model, ids, amask, per_ex.detach(), sel_d, sel_ids,
                                                                    C, args, device, mem, needle_starts=truth,
                                                                    filter_feats=ff, rescore=rescore,
                                                                    sel_scores=sel_scores)
                        loss = loss + args.recovery_weight * L_rec
                        ep_trig += nt; ep_rec += nr; ep_red += red; ep_true += ntrue
                opt.zero_grad(set_to_none=True); loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step(); step += 1
                ep_loss += loss.item()
                tr_counts = [c + d for c, d in zip(tr_counts, answer_counts(logits.detach(), ids, amask))]
                bar.set_postfix(loss=f"{loss.item():.3f}")
            dt = time.time() - t0
            mem_gb = peak_mem_gb(device)                     # training peak since last epoch's read
            mask_fn = lambda ids_: solve_mask(model, ids_, args.iters, sweep=args.sweep)[0]
            val = evaluate(model, val_loader, device, mask_fn)
            loc = needle_locality(model, val_ds, device, args.locality_examples, mask_fn)
            if not rec_on and args.oracle_warmup:                # warmup: read-path quality under the oracle mask
                oloc = needle_locality(model, val_ds, device, args.locality_examples, mask_fn, oracle=True)
                loc.update({f"oracle_{k}": v for k, v in oloc.items()})
            probe = probe_sequential(model, val_ds, device, args.probe_sequential, args.iters, args.sweep)
            vrec = {}
            if args.infer_recovery:                              # off by default: eval with re-admission, logged separately
                vr = evaluate_recovered(model, val_loader, device, mask_fn, args)
                vrec = {f"val_rec/{k}": v for k, v in vr.items()}
                print(f"  [infer-recovery] exact={vr['exact']:.4f} (plain {val['exact']:.4f}) "
                      f"fired={vr['fired_rate']:.2f} readmit={vr['readmit_rate']:.2f}")
            red_avg = ep_red / max(ep_rec, 1)
            rr = ep_trig / max(n_train, 1)
            mean = lambda v: sum(v) / max(len(v), 1)
            stage_metrics = {}
            if cur is not None:
                stage_metrics = {"train/stage": cur.stage, "train/stage_len": cur.length}
                adv, forced = cur.advance_if(loc["acc_memory"])
                if adv:
                    train_loader, val_loader, val_ds = stage_loaders(cfg, cur.overrides, cur.stage, tok, args.batch_size, args.seed)
                    stage_metrics["train/stage_forced"] = float(forced)
                    print(f"stage -> {cur.stage} ({cur.length} tokens){' [FORCED by stage-max-epochs]' if forced else ''}")
            n_batches = max(len(train_loader), 1)
            if run is not None:
                run.log({"global_step": step, "epoch": epoch, "val/loss": val["loss"], "val/token_acc": val["token_acc"],
                         "val/exact": val["exact"],
                         "train/loss_epoch": ep_loss / n_batches,
                         "train/token_acc": tr_counts[0] / max(tr_counts[1], 1),
                         "train/exact": tr_counts[2] / max(tr_counts[3], 1),
                         "train/recovery_on": float(rec_on), "train/rr": rr,
                         "train/flex_attention": float(flex_on),
                         "train/distill_on": float(distill_on), **stage_metrics,
                         "train/triggered": ep_trig, "train/recovered": ep_rec, "train/mean_reduction": red_avg,
                         "train/cstar_precision": ep_true / max(ep_rec, 1),
                         "train/mask_drift_first": mean(drift_first), "train/mask_drift_last": mean(drift_last),
                         "train/iters_used": mean(iters_used), "train/epoch_time": dt, "train/tokens_per_s": ep_tokens / dt,
                         "train/peak_mem_gb": mem_gb, "train/cur_mem_gb": cur_mem_gb(device),
                         **{f"val/{k}": v for k, v in loc.items()}, **probe, **vrec})
            print(f"epoch={epoch} rec={'on ' if rec_on else 'off'} "
                  f"train_loss={ep_loss / n_batches:.4f} train_exact={tr_counts[2] / max(tr_counts[3], 1):.4f} "
                  f"val_loss={val['loss']:.4f} "
                  f"val_token_acc={val['token_acc']:.4f} val_exact={val['exact']:.4f} "
                  f"needle[mem/win/lost]={loc['needle_memory']:.2f}/{loc['needle_window']:.2f}/{loc['needle_lost']:.2f} "
                  f"acc[mem/win/lost]={loc['acc_memory']:.2f}/{loc['acc_window']:.2f}/{loc['acc_lost']:.2f} "
                  f"rec[trig/rec/red]={ep_trig}/{ep_rec}/{red_avg:.2f} cstar_prec={ep_true / max(ep_rec, 1):.2f} rr={rr:.3f} "
                  f"drift={mean(drift_first):.3f}->{mean(drift_last):.3f} agree={probe.get('probe/mask_agreement', -1):.3f} "
                  f"epoch_s={dt:.1f}"
                  + (f" oracle_acc_mem={loc['oracle_acc_memory']:.2f}" if "oracle_acc_memory" in loc else ""))
            if args.stop_at_exact > 0 and (cur is None or cur.final):
                stop_hits = stop_hits + 1 if val["exact"] >= args.stop_at_exact else 0
                if stop_hits >= args.stop_patience:
                    if run is not None:
                        run.log({"global_step": step, "train/early_stop_epoch": epoch})
                    print(f"early stop at epoch {epoch}: val_exact >= {args.stop_at_exact} for {args.stop_patience} consecutive epochs")
                    break

        # once, on the trained model: AR exact + decode latency as its own timed benchmark
        t_gen = time.time()
        gen = evaluate_generation(model, val_ds, tok, device, args.generation_examples, mask_fn)
        t_gen = time.time() - t_gen
        if run is not None:
            run.log({"global_step": step, "final/generation_exact": gen, "final/generation_time_s": t_gen})
        print(f"final_generation_exact={gen:.4f} ({args.generation_examples} examples, {t_gen:.1f}s)")

    save_checkpoint(model, args)


if __name__ == "__main__":
    main()
