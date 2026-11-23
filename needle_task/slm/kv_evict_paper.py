"""H2O and TOVA as their papers run them, on LocalLM full-attention
Transformers, next to the chunk-level adaptations in kv_evict.

  h2o_paper   arXiv 2306.14048 (Sec. 5.1, App. A): the cache holds 20% of the prompt length, half heavy
              hitters and half most recent tokens, chosen independently per head and layer by accumulated
              attention. The prompt is read with full attention, then K heavy hitters and K recent tokens
              are kept. Each generated token: one heavy hitter per head is evicted, the oldest recent token
              takes its slot, and the new token enters the recent window.
  tova_paper  arXiv 2401.06104 (Sec. 4, Alg. 1, App. A): per layer, the cache holds 1/8 of the context;
              tokens are read one at a time and, whenever the cache exceeds its size, the token with the
              lowest head-mean attention from the newest query is dropped. No sink, no recent window.

Keys keep their original RoPE positions, as in kv_evict. Scores are fp32; outputs use the native SDPA call.
"""
from contextlib import nullcontext
import math

import torch
from torch.nn import functional as F

from .models import LocalLM
from ..transformer import rotate_half

PAPER = dict(h2o_paper=dict(cache_fraction=0.2, of='prompt', heavy_share=0.5, unit='token', scope='head',
                            prompt='dense, then select'),
             tova_paper=dict(cache_fraction=0.125, of='context', unit='token', scope='layer', prompt='streamed'))


def _check(model):
    c = model.reader.cfg if type(model) is LocalLM and model.architecture == 'transformer' else None
    if c is None or c.attention_window or c.attention_mode != 'standard' or c.input_conv_width:
        raise ValueError('Paper eviction policies need a full-attention standard LocalLM Transformer')


def _project(block, x, positions):
    """Rotated q, k and v [1, H, T, Dh] of one block, as needle_task.transformer computes them."""
    a, T = block.attn, x.size(1)
    q, k, v = (t.transpose(1, 2) for t in a.qkv(block.attn_norm(x)).view(1, T, 3, a.n_heads, a.head_dim).unbind(2))
    emb = torch.outer(positions.float(), a.rope.inv_freq.to(positions.device)); emb = torch.cat((emb, emb), -1)
    cos, sin = emb.cos().to(q.dtype), emb.sin().to(q.dtype)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin, v


def _finish(block, x, y):
    x = x + block.attn.out(y.transpose(1, 2).reshape(1, x.size(1), -1))
    return x + block.ffn(block.ffn_norm(x))


def _scale(a):
    return a.attention_multiplier / math.sqrt(a.head_dim)


class TOVA:
    """Per-layer caches of at most `budget` tokens; feed(ids) returns logits for every fed position.

    fast: once the caches are full, each token runs on fixed buffers of budget + 1 slots (the new token
    in the spare slot, the dropped slot overwritten by it), recorded once as a CUDA graph on GPU. Same
    policy as the concatenating path; only the storage order of keys differs."""

    def __init__(self, model, budget, fast=True):
        _check(model); self.reader, self.budget, self.length, self.fast = model.reader, budget, 0, fast
        self.k = self.v = self.slots = None
        self.bf16 = getattr(model, 'evaluation_precision', 'float32') == 'bfloat16'

    def feed(self, ids):
        r, T, room = self.reader, ids.size(1), self.budget - self.length
        if T > 1 and T > room:                                # dense while under budget, then one token at a time
            parts = ([ids[:, :room]] if room > 0 else []) + list(ids[:, max(room, 0):].split(1, 1))
            return torch.cat([self.feed(p) for p in parts], 1)
        if T == 1 and self.fast and self.length >= self.budget:
            return self._slot_feed(ids)
        pos = torch.arange(self.length, self.length + T, device=ids.device)
        x, ks, vs = r.tok_emb(ids), [], []
        for i, block in enumerate(r.blocks):
            q, k, v = _project(block, x, pos)
            if self.k is not None: k, v = torch.cat([self.k[i], k], 2), torch.cat([self.v[i], v], 2)
            n, a = k.size(2), block.attn
            if T > 1:                                         # still under budget: plain causal attention
                y = F.scaled_dot_product_attention(q, k, v, is_causal=self.k is None, scale=_scale(a),
                    attn_mask=None if self.k is None else torch.ones(T, n, dtype=torch.bool, device=ids.device).tril(n - T))
            else:
                y = F.scaled_dot_product_attention(q, k, v, scale=_scale(a))
                if n > self.budget:                           # drop the lowest head-mean attention of the newest query
                    probs = ((q.float() @ k.float().transpose(-1, -2)) * _scale(a)).softmax(-1)[0, :, -1].mean(0)
                    keep = torch.ones(n, dtype=torch.bool, device=ids.device); keep[probs.argmin()] = False
                    k, v = k[:, :, keep], v[:, :, keep]
            ks.append(k); vs.append(v)
            x = _finish(block, x, y)
        self.k, self.v, self.length = ks, vs, self.length + T
        return F.linear(r.norm(x), r.tok_emb.weight)

    def _slot_step(self):
        B, x = self.budget, self.reader.tok_emb(self.tok)
        for block, K, V in zip(self.reader.blocks, self.K, self.V):
            q, k, v = _project(block, x, self.pos); K[:, :, B:].copy_(k); V[:, :, B:].copy_(v)
            y = F.scaled_dot_product_attention(q, K, V, scale=_scale(block.attn))
            drop = ((q.float() @ K.float().transpose(-1, -2)) * _scale(block.attn)).softmax(-1)[0, :, -1].mean(0).argmin()
            K.index_copy_(2, drop.view(1), K[:, :, B:].clone()); V.index_copy_(2, drop.view(1), V[:, :, B:].clone())
            x = _finish(block, x, y)
        logits = F.linear(self.reader.norm(x), self.reader.tok_emb.weight)
        if self.out is None: self.out = logits.clone()      # first (warm-up or eager) step fixes the dtype
        else: self.out.copy_(logits)

    def _slot_feed(self, ids):
        # The CUDA graph runs under its own autocast without the weight-cast cache, as graph capture needs.
        ctx = torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False) if self.bf16 else nullcontext()
        with ctx:
            if self.slots is None:
                self.K = [torch.cat([k, k[:, :, :1]], 2) for k in self.k]; self.V = [torch.cat([v, v[:, :, :1]], 2) for v in self.v]
                self.k = self.v = None; self.tok, self.pos = ids.clone(), torch.tensor([self.length], device=ids.device)
                self.out = None
                if ids.is_cuda:                                # warm up on copies, then record one step
                    saved = [t.clone() for t in self.K + self.V]; s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s): self._slot_step()
                    torch.cuda.current_stream().wait_stream(s)
                    for t, c in zip(self.K + self.V, saved): t.copy_(c)
                    self.slots = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.slots): self._slot_step()
                else: self.slots = 'eager'
            self.tok.copy_(ids); self.pos.fill_(self.length)
            self.slots.replay() if self.slots != 'eager' else self._slot_step()
        self.length += 1
        return self.out.clone()


class H2O:
    """Per-(layer, head) caches of K heavy hitters + K recent tokens, K = int(0.2 * prompt length) // 2."""

    def __init__(self, model):
        _check(model); self.reader = model.reader

    def prefill(self, ids):
        r, P = self.reader, ids.size(1); dev = ids.device
        self.K = K = int(PAPER['h2o_paper']['cache_fraction'] * P) // 2
        if K < 1 or 2 * K >= P: raise ValueError('H2O needs a prompt longer than its cache')
        pos = torch.arange(P, device=dev); x = r.tok_emb(ids); self.k, self.v, self.acc = [], [], []
        for block in r.blocks:
            q, k, v = _project(block, x, pos); a = block.attn
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=_scale(a))
            acc = torch.zeros(a.n_heads, P, device=dev)       # attention each key received over the prompt
            for s in range(0, P, 1024):
                logits = (q[0, :, s:s + 1024].float() @ k[0].float().transpose(-1, -2)) * _scale(a)
                causal = pos[s:s + 1024, None] >= pos[None]
                acc += logits.masked_fill(~causal, float('-inf')).softmax(-1).sum(1)
            heavy = acc[:, :P - K].topk(K, -1).indices        # per head, from tokens outside the recent window
            idx = torch.cat([heavy, pos[P - K:].expand(a.n_heads, K)], 1)      # [H, 2K]: heavy, then recent
            self.k.append(k[0].gather(1, idx[..., None].expand(-1, -1, a.head_dim))[None])
            self.v.append(v[0].gather(1, idx[..., None].expand(-1, -1, a.head_dim))[None])
            self.acc.append(acc.gather(1, idx))
            x = _finish(block, x, y)
        self.length, self.oldest = P, 0                       # oldest recent token sits in slot K + oldest
        return F.linear(r.norm(x[:, -1:]), r.tok_emb.weight)

    def step(self, token):
        r, K, dev = self.reader, self.K, token.device
        x, pos, heads = r.tok_emb(token), torch.tensor([self.length], device=dev), None
        for i, block in enumerate(r.blocks):
            q, k, v = _project(block, x, pos); a = block.attn
            if heads is None: heads = torch.arange(a.n_heads, device=dev)
            kc, vc = torch.cat([self.k[i], k], 2), torch.cat([self.v[i], v], 2)
            y = F.scaled_dot_product_attention(q, kc, vc, scale=_scale(a))
            probs = ((q.float() @ kc.float().transpose(-1, -2)) * _scale(a)).softmax(-1)[0, :, 0]   # [H, 2K+1]
            acc = self.acc[i] + probs[:, :-1]
            victim, o = acc[:, :K].argmin(-1), K + self.oldest   # evict one heavy hitter per head; the
            for t in (self.k[i], self.v[i]): t[0, heads, victim] = t[0, :, o]   # oldest recent token takes its slot
            acc[heads, victim] = acc[:, o]
            self.k[i][0, :, o], self.v[i][0, :, o], acc[:, o] = k[0, :, 0], v[0, :, 0], probs[:, -1]
            self.acc[i] = acc
            x = _finish(block, x, y)
        self.length += 1; self.oldest = (self.oldest + 1) % K
        return F.linear(r.norm(x), r.tok_emb.weight)


def _context(model):
    return (torch.autocast('cuda', dtype=torch.bfloat16)
            if getattr(model, 'evaluation_precision', 'float32') == 'bfloat16' else nullcontext())


def paper_greedy_generate(model, input_ids, *, max_new_tokens, context_limit, device, policy, attention_mask=None,
                          fast=True):
    """evaluate.greedy_generate's contract under h2o_paper or tova_paper."""
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device); ids = ids[None] if ids.ndim == 1 else ids
    if ids.shape[1] + max_new_tokens > context_limit:
        raise ValueError('Prompt plus requested generation exceeds context_limit; truncation is forbidden')
    was_training = model.training; model.eval()
    try:
        with torch.no_grad(), _context(model):
            if policy == 'h2o_paper': d = H2O(model); logits, step = d.prefill(ids)[:, -1], d.step
            else:
                d = TOVA(model, int(PAPER['tova_paper']['cache_fraction'] * context_limit), fast=fast)
                logits, step = d.feed(ids)[:, -1], d.feed
            for i in range(max_new_tokens):
                token = logits.argmax(-1, keepdim=True); ids = torch.cat([ids, token], 1)
                if i + 1 < max_new_tokens: logits = step(token)[:, -1]
    finally:
        model.train(was_training)
    return {'sequences': ids, 'strategy': f'kv_eviction_{policy}', 'demonstrates_bounded_inference_allocation': False}


def paper_forward(model, input_ids, policy, *, context_limit):
    """Teacher-forced logits [1, L, V] under tova_paper (MQAR). h2o_paper reads its whole input densely, so
    teacher forcing would be the full model: refused, as for SnapKV."""
    if policy != 'tova_paper': raise ValueError('Only tova_paper has a streaming teacher-forced pass')
    with torch.no_grad(), _context(model):
        return TOVA(model, int(PAPER['tova_paper']['cache_fraction'] * context_limit)).feed(torch.as_tensor(input_ids))
