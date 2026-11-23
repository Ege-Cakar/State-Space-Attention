"""Attention Matching KV compaction (Zweiger, Fu, Guo, Kim, arXiv 2602.16284 v2; authors' code
github.com/adamzweiger/compaction at 2020f6d, MIT) as a baseline on LocalLM full-attention
Transformers.

Per row: the context (the prompt before the question) is read densely; every (layer, head) cache of it
is replaced by t entries (keys C_k, values C_v, attention bias beta); the question and the generated
tokens are then read over that prefix, uncompacted, at their true positions (the cache keeps the
context's logical length). A context that already fits in t is kept whole.

  budget     SSA's readable 576 counts everything attended when the answer starts:
             append   t = 576 - question tokens (generated tokens are appended on top)
             reserve  t = 576 - question tokens - (generated tokens - 1), so the cache never exceeds 576
  queries    context-prefill: the rotated queries of every context token in the dense read (their
             ContextPrefillQueryGenerator). Repeat-prefill would need positions past the models' 8,192.
             Their on-policy mode leaves context-prefill queries original, so it changes nothing here.
  methods    highest_attention = their AM-HighestAttnKeys config; omp = their AM-OMP config; omp_fast = their
             AM-OMP-fast (4 keys per step, NNLS refit every 2 steps), the one launched (AM-OMP ~410 s per row).
Uniform budget for all 96 heads (their nonuniform budgets need a per-model sensitivity sweep); no
self-study (these are not chat models). The algorithms are their functions, condensed; scores use the
model's scale (attention_multiplier / sqrt(head_dim)) where theirs use 1 / sqrt(head_dim).
"""
import functools
import math
import re

import torch
from torch.nn import functional as F

from .kv_evict_paper import _check, _context, _finish, _project, _scale

BUDGET = 576   # SSA-400M readable tokens: (34 memory + 1 window + 1 current) chunks of 16
METHODS = dict(
    highest_attention=dict(paper='AM-HighestAttnKeys', key_score='rms', nnls_iters=2,
                           w_bounds=[math.exp(-3), math.exp(3)], values='least squares'),
    omp=dict(paper='AM-OMP', keys_per_step=1, nnls_interval=1, nnls_iters=0, w_max=math.exp(7),
             drop_beta_below=-7.0, values='least squares'),
    omp_fast=dict(paper='AM-OMP-fast', keys_per_step=4, nnls_interval=2, nnls_iters=0, w_max=math.exp(7),
                  drop_beta_below=-7.0, values='least squares'))   # the one launched (AM-OMP ~410 s/row)
AM = {f'am_{m}_{g}': dict(method=m, generation=g, budget=BUDGET, queries='context_prefill', head_budgets='uniform',
                          **METHODS[m]) for m in METHODS for g in ('append', 'reserve')}
QUESTION = dict(niah=r'What (?:is|are all) the special magic', vt=r'Question: Find all variables',   # kvpress RULER
                cwe=r'Question: What are the 10 most common words', fwe=r'Question: Do not provide any explanation',
                qa=r'Answer the question based on the given documents\.')


def _exp(K, Q, scale):
    """exp(Q K^T scale - row max) in fp32, Q K^T in the inputs' dtype (their score precision)."""
    s = (Q @ K.T).float() * scale
    return torch.exp(s - s.max(1, keepdim=True)[0])


def _solve(X, Y):
    """Least squares by torch.linalg.lstsq (gels); on failure or NaN their fallback, Cholesky on X^T X + 1e-6 I."""
    if X.size(0) < X.size(1): raise ValueError('Fewer reference queries than unknowns')
    try:
        S = torch.linalg.lstsq(X, Y, driver='gels').solution
        if not torch.isnan(S).any(): return S
    except RuntimeError:
        pass
    A = X.T @ X; A = 0.5 * (A + A.T); A.diagonal().add_(1e-6)
    S = torch.cholesky_solve(X.T @ Y, torch.linalg.cholesky(A))
    if torch.isnan(S).any(): raise RuntimeError('NaNs in the Cholesky fallback')
    return S


def nnls(M, y, iters=0, lower=None, upper=None):
    """Their _nnls_pg: least squares clamped to [lower (default 1e-12), upper], then `iters` projected-gradient
    steps of size 1/L, L from three power iterations on a global-RNG start."""
    low = 1e-12 if lower is None else lower
    B = _solve(M, y[:, None])[:, 0].clamp_min_(low)
    if upper is not None: B = B.clamp_max_(upper)
    if iters == 0: return B
    u = torch.randn(M.size(1), device=M.device, dtype=M.dtype); u = u / (u.norm() + 1e-12)
    for _ in range(3):
        v = M @ u
        if v.norm() == 0: break
        v = v / v.norm(); u = M.T @ v
        if u.norm() == 0: break
        u = u / u.norm()
    eta = 1.0 / ((u @ (M.T @ (M @ u))).sqrt().clamp_min(1e-6) ** 2).clamp_min(1e-6)
    for _ in range(iters):
        B = (B - eta * (M.T @ (M @ B - y))).clamp_min_(low)
        if upper is not None: B = B.clamp_max_(upper)
    return B


def values(e, C1, beta, V, Q, scale):
    """C_v by least squares between the compacted and original attention outputs over the queries (their
    _compute_C2 with lstsq); e = _exp(K, Q, scale) of the original keys."""
    Y = (e / e.sum(1, keepdim=True)) @ V.float()
    s = (Q @ C1.T).float() * scale + beta.float(); x = torch.exp(s - s.max(1, keepdim=True)[0])
    return _solve(x / x.sum(1, keepdim=True), Y).to(V.dtype)


def highest_attention(K, V, Q, t, scale):
    """AM-HighestAttnKeys: the t keys of highest RMS attention, w = exp(beta) by NNLS in [e^-3, e^3] with two
    projected-gradient steps, then C_v. Returns C_k [t, d], beta [t], C_v [t, d], indices."""
    e = _exp(K, Q, scale); idx = torch.topk(torch.sqrt(((e / e.sum(1, keepdim=True)) ** 2).mean(0)), t).indices
    beta = nnls(e[:, idx], e.sum(1), 2, *METHODS['highest_attention']['w_bounds']).log().to(K.dtype)
    return K[idx], beta, values(e, K[idx], beta, V, Q, scale), idx


def omp(K, V, Q, t, scale, k=1, interval=1, upper=math.exp(7), cutoff=-7.0, lower=None):
    """AM-OMP (their OMPCompaction._select_keys_omp): greedily add the k keys most correlated with the
    attention-mass residual, refit w by NNLS every `interval` steps; with t keys, drop those with beta < cutoff
    (excluded for good) and refill, at most three times; then C_v. k=4, interval=2 is their AM-OMP-fast."""
    e = _exp(K, Q, scale); target = e.sum(1); T, dev = e.size(1), e.device
    sel, beta = torch.zeros(t, dtype=torch.long, device=dev), torch.zeros(t, device=dev)
    current, chosen, excluded = torch.zeros_like(target), torch.zeros(T, dtype=torch.bool, device=dev), torch.zeros(T, dtype=torch.bool, device=dev)
    fit = lambda: nnls(e[:, sel[:i]], target, 0, lower, upper)
    i, prev, step, refinements = 0, None, 0, 0
    while True:
        if i < t:
            corr = (e * (target - current).unsqueeze(1)).sum(0)
            take = min(k, T - int((chosen | excluded).sum()), t - i)
            if take == 0: break
            corr[chosen] = -float('inf'); corr[excluded] = -float('inf')
            for j in torch.topk(corr, take).indices:
                sel[i] = j; chosen[j] = True; i += 1
            M = e[:, sel[:i]]
            if prev is None or step % interval == 0: B = fit()
            else: B = torch.cat([prev, prev.new_full((i - prev.numel(),), 1e-12 if lower is None else lower)])
            prev = B; beta[:i] = B.log(); current = M @ B; step += 1
        elif cutoff is not None:
            refinements += 1
            if refinements > 3: break
            B = fit(); prev = B; beta[:i] = B.log()
            drop = beta[:i] < cutoff
            if not drop.any(): break
            out = sel[:i][drop]; excluded[out] = True; chosen[out] = False
            keep = (~drop).nonzero()[:, 0]; n = keep.numel()
            sel[:n] = sel[keep]; beta[:n] = beta[keep]; i = n
            current = e[:, sel[:i]] @ fit(); prev = None; step += 1
        else:
            if interval > 1: beta[:i] = fit().log()
            break
    idx = sel[:i]; b = beta[:i].to(K.dtype)
    return K[idx], b, values(e, K[idx], b, V, Q, scale), idx


COMPACT = dict(highest_attention=highest_attention, omp=omp, omp_fast=functools.partial(omp, k=4, interval=2))


class CompactedDecoder:
    """compact(context ids, t) reads the context densely and compacts every (layer, head) to t entries;
    feed(ids) then reads further tokens over [compacted prefix (bias beta), appended tokens (bias 0)],
    returning logits for every fed position."""

    def __init__(self, model, method):
        _check(model); self.reader, self.method = model.reader, method

    def compact(self, ids, t):
        r, T = self.reader, ids.size(1); pos = torch.arange(T, device=ids.device)
        x, self.k, self.v, self.bias = r.tok_emb(ids), [], [], []
        for block in r.blocks:
            q, k, v = _project(block, x, pos); s = _scale(block.attn)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=s)
            if T > t:   # fp32 algebra stays fp32 (autocast would cast its matmuls to bf16)
                with torch.autocast(ids.device.type, enabled=False):
                    heads = [COMPACT[self.method](k[0, h], v[0, h], q[0, h], t, s) for h in range(k.size(1))]
                # OMP may return fewer than t keys (its drops can exhaust them): pad with masked entries
                pad = lambda x, value=0.: F.pad(x, (0, 0) * (x.ndim - 1) + (0, t - x.size(0)), value=value)
                k, beta, v = (torch.stack([pad(h[j], -float('inf') if j == 1 else 0.) for h in heads])[None] for j in range(3))
            else:
                beta = k.new_zeros(1, k.size(1), T)
            self.k.append(k); self.v.append(v); self.bias.append(beta)
            x = _finish(block, x, y)
        self.length = T

    def feed(self, ids):
        r, T = self.reader, ids.size(1); pos = torch.arange(self.length, self.length + T, device=ids.device)
        x = r.tok_emb(ids)
        for i, block in enumerate(r.blocks):
            q, k, v = _project(block, x, pos); n = self.k[i].size(2)
            self.k[i], self.v[i] = torch.cat([self.k[i], k], 2), torch.cat([self.v[i], v], 2)
            self.bias[i] = torch.cat([self.bias[i], self.bias[i].new_zeros(1, k.size(1), T)], 2)
            mask = self.bias[i][:, :, None].expand(-1, -1, T, -1).to(q.dtype).clone()
            mask[..., n:].masked_fill_(~torch.ones(T, T, dtype=torch.bool, device=ids.device).tril(), float('-inf'))
            y = F.scaled_dot_product_attention(q, self.k[i], self.v[i], attn_mask=mask, scale=_scale(block.attn))
            x = _finish(block, x, y)
        self.length += T
        return F.linear(r.norm(x), r.tok_emb.weight)


def compacted_size(policy, question, generated):
    """t for a row: SSA's 576 minus the question, minus generated - 1 tokens when reserving room."""
    spec = AM[policy]
    return spec['budget'] - question - (generated - 1 if spec['generation'] == 'reserve' else 0)


def context_length(row, prompt, tokenizer=None):
    """Prompt tokens before the question. MKVT: the row's query_token_start. RULER: kvpress's context/question
    split (simonjegou/ruler, which the paper evaluates): the question starts at the last occurrence of the
    task's question sentence; a token straddling that character goes to the question."""
    if row.get('task') == 'mkvt':
        n = row['query_token_start']
    else:
        starts = [m.start() for m in re.finditer(QUESTION[row['task'].split('_')[0]], row['input'])]
        if not starts or not row['training_prompt'].startswith(row['input']):
            raise ValueError('RULER row has no question sentence')
        encoded = tokenizer(row['training_prompt'], add_special_tokens=False, return_offsets_mapping=True)
        if encoded['input_ids'] != list(prompt):
            raise ValueError('Retokenized RULER prompt differs from the prepared tokens')
        n = next(i for i, (a, b) in enumerate(encoded['offset_mapping']) if b > starts[-1])
    if not 0 < n < len(prompt): raise ValueError('Question boundary outside the prompt')
    return n


def am_greedy_generate(model, input_ids, *, max_new_tokens, context_limit, device, policy, context_length):
    """evaluate.greedy_generate's contract under Attention Matching: compact the first context_length prompt
    tokens to compacted_size(...), then read the question and decode greedily over the compacted cache."""
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device); ids = ids[None] if ids.ndim == 1 else ids
    if ids.shape[1] + max_new_tokens > context_limit:
        raise ValueError('Prompt plus requested generation exceeds context_limit; truncation is forbidden')
    if not 0 < context_length < ids.shape[1]: raise ValueError('The question must be nonempty')
    t = compacted_size(policy, ids.shape[1] - context_length, max_new_tokens)
    if t < 1: raise ValueError('Question and reserved generation exceed the budget')
    was_training = model.training; model.eval(); torch.manual_seed(0)   # NNLS power iteration
    try:
        with torch.no_grad(), _context(model):
            d = CompactedDecoder(model, AM[policy]['method']); d.compact(ids[:, :context_length], t)
            logits = d.feed(ids[:, context_length:])[:, -1]
            for i in range(max_new_tokens):
                token = logits.argmax(-1, keepdim=True); ids = torch.cat([ids, token], 1)
                if i + 1 < max_new_tokens: logits = d.feed(token)[:, -1]
    finally:
        model.train(was_training)
    return {'sequences': ids, 'strategy': f'kv_eviction_{policy}', 'demonstrates_bounded_inference_allocation': False}
