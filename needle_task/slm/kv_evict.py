"""Training-free KV-cache eviction for full-attention LocalLM Transformers at SSA's readable budget.

The reader runs chunk by chunk over a cache of whole C-token chunks: at most M memory chunks,
the w newest complete chunks, and the current chunk (read causally), i.e. SSA's readable budget
R = (M+w+1)C. When a chunk completes and more than M chunks sit outside the window, one chunk is
evicted from every layer at once (one membership, as in SSA), chosen by the policy:
  full           no eviction (checks this decoder against the native forward); the only policy
                 for a windowed Transformer, whose native attention window is applied as a mask
  streaming_llm  keep chunk 0 as the attention sink; evict the oldest other chunk
  h2o            cumulative attention each key has received, summed over layers, heads, queries
  tova           the newest query's attention, head-mean, summed over layers (overwritten each step)
  snapkv         dense prefill; keep the M chunks the last prompt chunk attends to most (token
                 scores max-pooled, kernel 7); memory is then frozen and generated tokens use
                 the window. It sees the question before choosing: report it separately.
Keys keep their original RoPE positions. Scores are fp32; the read mirrors the native
bf16/SDPA forward of needle_task.transformer.
"""
from contextlib import nullcontext
import math

import torch
from torch.nn import functional as F

from .models import LocalLM
from ..transformer import rotate_half

POLICIES = ('full', 'streaming_llm', 'h2o', 'tova', 'snapkv')
BUDGET = dict(chunk=16, mem_chunks=34, window_chunks=1, pool=7)   # SSA-400M: R = 36 * 16 = 576


class EvictingDecoder:
    """Feed tokens with run(ids); returns logits. Batch size one; caller owns no_grad."""

    def __init__(self, model, policy, *, chunk=BUDGET['chunk'], mem_chunks=BUDGET['mem_chunks'],
                 window_chunks=BUDGET['window_chunks'], pool=BUDGET['pool']):
        if type(model) is not LocalLM or model.architecture != 'transformer':
            raise ValueError('Eviction baselines need a LocalLM Transformer')
        c = model.reader.cfg
        if policy not in POLICIES:
            raise ValueError(f'Unknown eviction policy: {policy}')
        if c.attention_mode != 'standard' or c.input_conv_width or (c.attention_window and policy != 'full'):
            raise ValueError('Eviction baselines need a full-attention standard Transformer; '
                             'a windowed one decodes only without eviction')
        self.reader, self.policy, self.window = model.reader, policy, c.attention_window
        self.C, self.M, self.w, self.pool = chunk, mem_chunks, window_chunks, pool
        precision = getattr(model, 'evaluation_precision', 'float32')
        self.context = (torch.autocast('cuda', dtype=torch.bfloat16) if precision == 'bfloat16'
                        else nullcontext())
        self.k = self.v = None
        self.pos = self.score = None                 # absolute positions / fp32 scores of cached keys
        self.length = 0
        self.frozen = False                          # snapkv after its one-shot selection

    def _rope(self, attn, positions, dtype):
        freqs = torch.outer(positions.float(), attn.rope.inv_freq.to(positions.device))
        emb = torch.cat((freqs, freqs), -1)[None, None]
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _layers(self, ids, dense=False, observe=0):
        """One block of tokens at positions length.. through every layer. dense: plain causal
        prefill (snapkv); observe: accumulate the attention of the last `observe` queries."""
        r, T, dev = self.reader, ids.size(1), ids.device
        positions = torch.arange(self.length, self.length + T, device=dev)
        n = 0 if self.pos is None else self.pos.numel()
        mask = torch.ones(T, n + T, dtype=torch.bool, device=dev)
        mask[:, n:] = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
        if self.window:  # native rule: keys at distance 0..window-1 from the query
            keys = positions if n == 0 else torch.cat([self.pos, positions])
            mask &= positions[:, None] - keys[None, :] < self.window
        scored = self.policy in ('h2o', 'tova') or observe
        acc = torch.zeros(n + T, device=dev) if scored else None
        x = r.tok_emb(ids)
        ks, vs = [], []
        for i, block in enumerate(r.blocks):
            a = block.attn
            q, k, v = a.qkv(block.attn_norm(x)).view(1, T, 3, a.n_heads, a.head_dim).unbind(2)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            cos, sin = self._rope(a, positions, q.dtype)
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            if n:
                k, v = torch.cat([self.k[i], k], 2), torch.cat([self.v[i], v], 2)
            scale = a.attention_multiplier / math.sqrt(a.head_dim)
            y = (F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale) if dense else
                 F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale))
            if scored:
                rows = q[:, :, -observe:] if observe else q
                logits = (rows.float() @ k.float().transpose(-1, -2)) * scale
                probs = logits.masked_fill(~mask[-rows.size(2):], float('-inf')).softmax(-1)[0]
                acc += (probs[:, -1].mean(0) if self.policy == 'tova' and not observe
                        else probs.sum((0, 1)))
            ks.append(k); vs.append(v)
            x = x + a.out(y.transpose(1, 2).reshape(1, T, -1))
            x = x + block.ffn(block.ffn_norm(x))
        self.k, self.v = ks, vs
        self.pos = positions if n == 0 else torch.cat([self.pos, positions])
        if self.policy == 'h2o':
            self.score = acc if n == 0 else torch.cat([self.score, self.score.new_zeros(T)]) + acc
        elif scored:
            self.score = acc
        self.length += T
        return r.norm(x)

    def _logits(self, hidden):
        return F.linear(hidden, self.reader.tok_emb.weight)

    def _keep(self, keep):
        self.k = [t[:, :, keep] for t in self.k]; self.v = [t[:, :, keep] for t in self.v]
        self.pos = self.pos[keep]
        if self.score is not None:
            self.score = self.score[keep]

    def _evict(self):
        """After a chunk completes: if more than M chunks lie outside the window, drop one."""
        if self.policy == 'full':
            return
        chunks = self.pos // self.C
        outside = chunks.unique()
        outside = outside[outside < self.length // self.C - self.w]
        if outside.numel() <= self.M:
            return
        if outside.numel() > self.M + 1:
            raise RuntimeError('More than one chunk to evict: budget invariant broken')
        if self.frozen:                               # snapkv: the chunk leaving the window goes
            victim = outside.max()
        elif self.policy == 'streaming_llm':
            victim = outside[outside != 0].min()
        else:
            per_chunk = torch.zeros(int(chunks.max()) + 1, device=chunks.device).index_add_(0, chunks, self.score)
            victim = outside[per_chunk[outside].argmin()]
        self._keep(chunks != victim)

    def _snapkv(self, ids):
        """Dense prefill, then keep the M chunks outside the window that the last prompt chunk
        attends to most (token scores summed over layers, heads, queries; max-pooled)."""
        L = ids.size(1); observe = min(self.C, L)
        logits = self._logits(self._layers(ids, dense=True, observe=observe)[:, -1:])
        tokens = F.max_pool1d(self.score[None, None, :L - observe], self.pool, 1, self.pool // 2)[0, 0]
        chunks = self.pos // self.C
        outside = chunks.unique()
        outside = outside[outside < L // self.C - self.w]
        if outside.numel() > self.M:
            per_chunk = torch.zeros(int(chunks.max()) + 1, device=chunks.device).index_add_(
                0, chunks[:L - observe], tokens)
            kept = outside[per_chunk[outside].topk(self.M).indices]
            self._keep(~torch.isin(chunks, outside) | torch.isin(chunks, kept))
        self.frozen, self.score = True, None
        return logits

    def run(self, ids, all_logits=False):
        """Feed ids [1, T]; returns last-position logits [1, V] (or all [1, T, V])."""
        if ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1):
            raise ValueError('EvictingDecoder takes one nonempty sequence at a time')
        out = []
        with self.context:
            if self.policy == 'snapkv' and not self.frozen:
                if all_logits:
                    raise ValueError('SnapKV has no prefill boundary for teacher-forced scoring')
                return self._snapkv(ids)[:, -1]
            start = 0
            while start < ids.size(1):                # blocks never cross a chunk boundary
                end = min(ids.size(1), start + self.C - self.length % self.C)
                hidden = self._layers(ids[:, start:end])
                out.append(self._logits(hidden if all_logits else hidden[:, -1:]))
                if self.length % self.C == 0:
                    self._evict()
                start = end
            return torch.cat(out, 1) if all_logits else out[-1][:, -1]


def eviction_settings(policy):
    """What the evaluator records: the chunk budget here, or the paper settings (kv_evict_paper)."""
    from .kv_compact_am import AM
    from .kv_evict_paper import PAPER
    from .kv_learned_eviction import CAP, POLICY
    return dict(policy=policy, **(PAPER[policy] if policy in PAPER else AM[policy] if policy in AM
                                  else CAP if policy == POLICY else BUDGET))


def evicting_greedy_generate(model, input_ids, *, max_new_tokens, context_limit, device, policy,
                             **budget):
    """evaluate.greedy_generate's contract under an eviction policy."""
    from .kv_compact_am import AM, am_greedy_generate
    from .kv_evict_paper import PAPER, paper_greedy_generate
    from .kv_learned_eviction import POLICY, learned_greedy_generate
    if policy == POLICY:
        return learned_greedy_generate(model, input_ids, max_new_tokens=max_new_tokens, context_limit=context_limit,
                                       device=device)
    if policy in AM:
        return am_greedy_generate(model, input_ids, max_new_tokens=max_new_tokens, context_limit=context_limit,
                                  device=device, policy=policy, **budget)
    if policy in PAPER:
        return paper_greedy_generate(model, input_ids, max_new_tokens=max_new_tokens,
                                     context_limit=context_limit, device=device, policy=policy)
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    ids = ids[None] if ids.ndim == 1 else ids
    if ids.shape[1] + max_new_tokens > context_limit:
        raise ValueError('Prompt plus requested generation exceeds context_limit; truncation is forbidden')
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            decoder = EvictingDecoder(model, policy, **budget)
            logits = decoder.run(ids)
            for i in range(max_new_tokens):
                token = logits.argmax(-1, keepdim=True)
                ids = torch.cat([ids, token], 1)
                if i + 1 < max_new_tokens:
                    logits = decoder.run(token)
    finally:
        model.train(was_training)
    return {'sequences': ids, 'strategy': f'kv_eviction_{policy}',
            'demonstrates_bounded_inference_allocation': False}


def evicting_forward(model, input_ids, policy, context_limit=None, **budget):
    """Teacher-forced logits [1, L, V] under a streaming eviction policy (MQAR)."""
    from .kv_compact_am import AM
    from .kv_evict_paper import PAPER, paper_forward
    from .kv_learned_eviction import POLICY, learned_forward
    if policy == POLICY:
        return learned_forward(model, input_ids)[0]
    if policy in AM:
        raise ValueError('Attention Matching compacts the context before a question; MQAR is skipped')
    if policy in PAPER:
        return paper_forward(model, input_ids, policy, context_limit=context_limit)
    with torch.no_grad():
        return EvictingDecoder(model, policy, **budget).run(input_ids, all_logits=True)
