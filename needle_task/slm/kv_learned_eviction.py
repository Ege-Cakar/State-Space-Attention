"""Streaming decoder for the DCP / DMS models with SSA's 576-token cap.

Each method keeps tokens by its own learned rule (needle_task.learned_eviction, evaluation form):
  DCP  per layer, shared by the heads: key j stays while every later query n has x[n, j] > 0; a drop is permanent.
  DMS  per layer and head: key j leaves once q - j > window if logit_{j+1} > 0.
On top, the cap: at every 16-token boundary each layer (DCP) or head (DMS) keeps at most CAP - BLOCK = 560 cached
tokens, so with the next 16 tokens at most 576 are readable by any query, the same accounting as SSA's 34 memory
chunks + window chunk + current chunk and the chunk eviction baselines (kv_evict). The cap removes, permanently, the
tokens each method itself ranks lowest: DCP the smallest interaction logit a token has had from any later query
(its margin from being dropped), DMS the highest eviction logit outside its window (closest to being flagged).
Keys keep their original RoPE positions; K/V stay in memory and a mask hides removed tokens (this measures accuracy,
not allocation). Statistics per row: the tokens the method's own rule keeps at the last query ('rule'), the tokens
readable after the cap ('kept'), the largest rule count at any boundary, and the number of cap removals.
"""
from contextlib import nullcontext
import math

import torch
from torch.nn import functional as F

from ..learned_eviction import ARCHITECTURES
from ..transformer import rotate_half
from .models import LocalLM

CAP = dict(tokens=576, block=16)
POLICY = 'learned_cap576'


class LearnedEvictionDecoder:
    """Feed tokens with run(ids); returns logits. Batch size one; caller owns no_grad."""

    def __init__(self, model, *, cap=CAP['tokens'], block=CAP['block']):
        if type(model) is not LocalLM or model.architecture not in ARCHITECTURES:
            raise ValueError('The learned-eviction decoder needs a DCP or DMS model')
        self.reader = r = model.reader
        self.method, self.e, self.cap, self.block = r.method, r.eviction, cap, block
        if cap <= block or (self.method == 'dms' and cap - block <= self.e['window']):
            raise ValueError('The cap must leave room beyond the block and the DMS window')
        precision = getattr(model, 'evaluation_precision', 'float32')
        self.context = torch.autocast('cuda', dtype=torch.bfloat16) if precision == 'bfloat16' else nullcontext()
        n = len(r.blocks)
        self.k, self.v, self.score, self.removed = [None]*n, [None]*n, [None]*n, [None]*n
        self.kint = [None]*n            # DCP interaction keys
        self.length, self.removals, self.peak = 0, 0, 0

    def _rope(self, attn, positions, dtype):
        freqs = torch.outer(positions.float(), attn.rope.inv_freq.to(positions.device))
        emb = torch.cat((freqs, freqs), -1)[None, None]
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _visible(self, i, gate, h, x, positions):
        """Mask [T, n] (DCP) or [H, T, n] (DMS) of keys each new query reads; updates the layer's rule state."""
        T, P, dev = positions.numel(), self.length, positions.device
        n = P + T; keys = torch.arange(n, device=dev)
        later = positions[:, None] > keys[None, :]                         # query after key
        if self.method == 'dcp':
            with torch.autocast(dev.type, enabled=False):
                kint = F.linear(h.float()[0], gate.k.weight.float())
                qint = F.linear(h.float()[0], gate.q.weight.float())
            self.kint[i] = kint if P == 0 else torch.cat([self.kint[i], kint])
            x = qint @ self.kint[i].T / math.sqrt(gate.rank) + gate.interaction_bias.float()   # [T, n]
            low = torch.full((T,), math.inf, device=dev)
            self.score[i] = low if P == 0 else torch.cat([self.score[i], low])
            self.removed[i] = torch.zeros(n, dtype=torch.bool, device=dev) if P == 0 else \
                torch.cat([self.removed[i], torch.zeros(T, dtype=torch.bool, device=dev)])
            dropped_here = ((x <= 0) & later).cumsum(0) > 0
            visible = (~dropped_here & (self.score[i] > 0)[None] & ~self.removed[i][None]
                       & (positions[:, None] >= keys[None, :]))
            self.score[i] = torch.minimum(self.score[i], x.masked_fill(~later, math.inf).amin(0))
            return visible
        e = self.e
        logit = gate.logits(x, e['logit_scale'], e['logit_offset'])[0]       # [H, T]
        self.score[i] = logit if P == 0 else torch.cat([self.score[i], logit], 1)
        H = logit.size(0)
        self.removed[i] = torch.zeros(H, n, dtype=torch.bool, device=dev) if P == 0 else \
            torch.cat([self.removed[i], torch.zeros(H, T, dtype=torch.bool, device=dev)], 1)
        flagged = F.pad(self.score[i][:, 1:] > 0, (0, 1), value=False)       # decision about j made at j + 1
        far = positions[:, None] - keys[None, :] > e['window']
        return (positions[:, None] >= keys[None, :])[None] & ~(far[None] & flagged[:, None]) & ~self.removed[i][:, None]

    def _layers(self, ids):
        r, T = self.reader, ids.size(1)
        positions = torch.arange(self.length, self.length + T, device=ids.device)
        x = r.tok_emb(ids)
        for i, block in enumerate(r.blocks):
            a = block.attn; h = block.attn_norm(x)
            q, k, v = a.qkv(h).view(1, T, 3, a.n_heads, a.head_dim).unbind(2)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            cos, sin = self._rope(a, positions, q.dtype)
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            if self.length:
                k, v = torch.cat([self.k[i], k], 2), torch.cat([self.v[i], v], 2)
            self.k[i], self.v[i] = k, v
            mask = self._visible(i, block.eviction, h, x, positions)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask if mask.ndim == 3 else mask[None])
            x = x + a.out(y.transpose(1, 2).reshape(1, T, -1))
            x = x + block.ffn(block.ffn_norm(x))
        self.length += T
        return r.norm(x)

    def counts(self):
        """(rule, kept) per layer [L] (DCP) or layer x head [L, H] (DMS) for the next query at position length."""
        rule, kept = [], []
        for i in range(len(self.reader.blocks)):
            if self.method == 'dcp':
                own = self.score[i] > 0
            else:
                keys = torch.arange(self.length, device=self.score[i].device)
                flagged = F.pad(self.score[i][:, 1:] > 0, (0, 1), value=False)
                own = ~(flagged & (self.length - keys > self.e['window']))
            rule.append(own.sum(-1)); kept.append((own & ~self.removed[i]).sum(-1))
        return torch.stack(rule), torch.stack(kept)

    def _enforce(self):
        """At a block boundary: keep at most cap - block cached tokens per layer (DCP) / head (DMS)."""
        limit = self.cap - self.block
        for i in range(len(self.reader.blocks)):
            if self.method == 'dcp':
                alive = (self.score[i] > 0) & ~self.removed[i]
                extra = int(alive.sum()) - limit
                if extra > 0:
                    victims = self.score[i].masked_fill(~alive, math.inf).topk(extra, largest=False).indices
                    self.removed[i][victims] = True; self.removals += extra
                continue
            keys = torch.arange(self.length, device=self.score[i].device)
            flagged = F.pad(self.score[i][:, 1:] > 0, (0, 1), value=False)
            far = self.length - keys > self.e['window']
            alive = ~(flagged & far) & ~self.removed[i]
            nxt = F.pad(self.score[i][:, 1:], (0, 1), value=-math.inf)        # eviction logit of j is logit_{j+1}
            for h in range(alive.size(0)):
                extra = int(alive[h].sum()) - limit
                if extra > int((alive[h] & far).sum()):
                    raise RuntimeError('The DMS window alone exceeds the cap')
                if extra > 0:
                    victims = nxt[h].masked_fill(~(alive[h] & far), -math.inf).topk(extra).indices
                    self.removed[i][h, victims] = True; self.removals += extra

    def run(self, ids, all_logits=False):
        """Feed ids [1, T]; returns last-position logits [1, V] (or all [1, T, V])."""
        if ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1):
            raise ValueError('The decoder takes one nonempty sequence at a time')
        out = []
        with self.context:
            start = 0
            while start < ids.size(1):                  # blocks never cross a cap boundary
                end = min(ids.size(1), start + self.block - self.length % self.block)
                hidden = self._layers(ids[:, start:end])
                out.append(F.linear(hidden if all_logits else hidden[:, -1:], self.reader.tok_emb.weight))
                if self.length % self.block == 0:
                    self.peak = max(self.peak, int(self.counts()[0].max()))
                    self._enforce()
                start = end
        return torch.cat(out, 1) if all_logits else out[-1][:, -1]

    def stats(self):
        rule, kept = self.counts()
        return dict(length=self.length, rule_mean=float(rule.float().mean()), rule_max=int(rule.max()),
                    kept_mean=float(kept.float().mean()), kept_max=int(kept.max()),
                    rule_peak=max(self.peak, int(rule.max())), cap_removals=self.removals)


def learned_greedy_generate(model, input_ids, *, max_new_tokens, context_limit, device, **_):
    """evaluate.greedy_generate's contract under the learned rule and the cap; adds per-row cache statistics."""
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    ids = ids[None] if ids.ndim == 1 else ids
    if ids.shape[1] + max_new_tokens > context_limit:
        raise ValueError('Prompt plus requested generation exceeds context_limit; truncation is forbidden')
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            decoder = LearnedEvictionDecoder(model)
            logits = decoder.run(ids)
            prompt = decoder.stats()
            for i in range(max_new_tokens):
                token = logits.argmax(-1, keepdim=True)
                ids = torch.cat([ids, token], 1)
                if i + 1 < max_new_tokens:
                    logits = decoder.run(token)
    finally:
        model.train(was_training)
    return {'sequences': ids, 'strategy': 'kv_eviction_' + POLICY, 'cache': dict(prompt=prompt, end=decoder.stats()),
            'demonstrates_bounded_inference_allocation': False}


def learned_forward(model, input_ids):
    """Teacher-forced logits [1, L, V] under the learned rule and the cap, and the row's cache statistics."""
    with torch.no_grad():
        decoder = LearnedEvictionDecoder(model)
        logits = decoder.run(input_ids, all_logits=True)
    return logits, dict(end=decoder.stats())
