"""How SSA's scorer keeps chunks on long language-modeling windows (an evaluation-only
diagnostic): does it act as a sliding window over chunks, or keep chunks some other way?

Input per sequence: Membership.residents[b] ([T, M] chunk ids, -1 = empty slot) and Membership.decisions[b]
([E] dropped chunk per decision). Chunk step k reads residents[k], the state before step k's admission, so with
window w the eligible chunks at step k are 0 .. k-w-1 and a sliding window over chunks would hold exactly
k-w-M .. k-w-1 (ssa_parallel.replay). Under that policy every chunk stays exactly M steps and every decision
drops the oldest chunk on the slate.
"""
import numpy as np

AGE_EDGES = (0, 576, 1024, 2048, 4096, 8192)          # tokens from a resident chunk's start to the query chunk's start
SURVIVAL_BINS = ((0, 0), (1, 33), (34, 34), (35, 127), (128, 255), (256, None))   # steps resident, None = open
SURVIVAL_HORIZON = 256                                   # chunks whose 256 following steps all exist


def forced_membership(rule, B, T, cfg, device):
    """Membership over T chunks from a fixed rule: 'swa' drops the oldest chunk, keeping
    the M most recent; 'sink1_swa' never drops chunk 0 and otherwise drops the oldest (chunk 0 + the M-1 most recent)."""
    from .. import ssa_parallel as sp
    decide = {'swa': sp.decide_recency, 'sink1_swa': sp.decide_recency_keep0}[rule](cfg.chunk_size)
    return sp.replay(B, T, cfg, device, decide)


def read_with(model, ids, mem):
    """An SSA LocalLM's logits under a given membership: the evaluation read (forward_parallel on the raw token
    embeddings) without STE weights, whose forward value is exactly 1."""
    from ..ssa_parallel import forward_parallel, frozen_features
    return forward_parallel(model.reader, ids, mem, embeddings=frozen_features(model.reader, ids, 'tokens').flatten(1, 2))


def check_layout(res, w):
    """Raise unless each step holds only eligible chunks and memory fills with every eligible chunk in order."""
    T, M = res.shape
    for k in range(T):
        held = res[k][res[k] >= 0]
        eligible = max(k - w, 0)
        if held.size and held.max() >= eligible:
            raise ValueError(f'step {k}: resident chunk {held.max()} is not yet eligible')
        if eligible <= M and sorted(held.tolist()) != list(range(eligible)):
            raise ValueError(f'step {k}: memory did not admit every eligible chunk before filling')


def sequence_stats(res, decisions, w, chunk):
    """Per-sequence retention statistics over the steps where more chunks are eligible than slots."""
    res, decisions = np.asarray(res), np.asarray(decisions)
    T, M = res.shape
    check_layout(res, w)
    steps = np.arange(w + M + 1, T)
    held = res[steps]                                                   # [S, M], full from here on
    if (held < 0).any(): raise ValueError('memory has empty slots after filling')
    window = (held >= (steps - w - M)[:, None]) & (held <= (steps - w - 1)[:, None])
    ages = (steps[:, None] - held) * chunk
    # Decision e drops one of the slate's M+1 chunks (residents ++ candidate k-w) at step k = w + M + e.
    slate_steps = w + M + np.arange(decisions.size)
    oldest = np.array([res[k][res[k] >= 0].min() for k in slate_steps])
    candidate = slate_steps - w
    # Survival: steps a chunk spends in memory after its admission decision; contiguity is checked.
    survival = []
    for j in range(M, T - w - 1 - SURVIVAL_HORIZON + 1):
        present = np.flatnonzero((res[j + w + 1:] == j).any(1))
        if present.size and (present[0] != 0 or present[-1] != present.size - 1):
            raise ValueError(f'chunk {j} left memory and came back')
        survival.append(present.size)
    return dict(
        window_overlap_by_step=window.mean(1), query_tokens=steps * chunk,
        age_counts=np.histogram(ages, bins=AGE_EDGES)[0], last_step_age_counts=np.histogram(ages[-1], bins=AGE_EDGES)[0],
        first_chunk_resident=(held == 0).any(1).mean(),
        drop_oldest=(decisions == oldest).mean(), drop_candidate=(decisions == candidate).mean(),
        survival=np.array(survival))


def summarize(per_sequence, band_tokens=1024):
    """Pool sequence_stats over sequences: window overlap by 1K query band, age shares, drop shares, survival bins."""
    overlap = np.concatenate([s['window_overlap_by_step'] for s in per_sequence])
    query = np.concatenate([s['query_tokens'] for s in per_sequence])
    bands = {f'{a}-{a + band_tokens}': float(overlap[(query >= a) & (query < a + band_tokens)].mean())
             for a in range(0, int(query.max()) + 1, band_tokens) if ((query >= a) & (query < a + band_tokens)).any()}
    share = lambda c: (c / c.sum()).round(4).tolist()
    labels = [f'{a}-{b}' for a, b in zip(AGE_EDGES, AGE_EDGES[1:])]
    survival = np.concatenate([s['survival'] for s in per_sequence])
    bins = {(f'{lo}+' if hi is None else f'{lo}-{hi}' if lo != hi else str(lo)):
            float(((survival >= lo) & (survival <= (hi if hi is not None else np.inf))).mean()) for lo, hi in SURVIVAL_BINS}
    mean = lambda key: float(np.mean([s[key] for s in per_sequence]))
    return dict(
        sequences=len(per_sequence), window_overlap=float(overlap.mean()), window_overlap_by_query_band=bands,
        resident_age_share=dict(zip(labels, share(sum(s['age_counts'] for s in per_sequence)))),
        last_step_resident_age_share=dict(zip(labels, share(sum(s['last_step_age_counts'] for s in per_sequence)))),
        first_chunk_resident=mean('first_chunk_resident'), drop_oldest=mean('drop_oldest'),
        drop_candidate=mean('drop_candidate'), survival_steps_share=bins,
        survival_median=float(np.median(survival)), survival_chunks=int(survival.size))
