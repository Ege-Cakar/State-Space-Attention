"""Native LocalLM prefill followed by inference-only K/V caching.

Prefill retains the native reader's batched kernels. Persistent SSA K/V is pruned
at chunk boundaries; token IDs retain the full history and prefill still has the
native full-prefix peak allocation. Optional native_flex decoding also allocates
one layer of prefix-sized K/V scratch to preserve absolute key tile positions.
This is not a bounded-total-state claim.
Changing query shapes/kernels can change floating-point rounding: validate greedy
outputs on the actual checkpoint/device/precision before using evaluation scores.
"""
from contextlib import nullcontext

import torch
from torch.nn import functional as F

from .models import LocalLM
from ..ssa import apply_rope, rope_tables
from ..ssa_parallel import chunk_scores, entry_table, frozen_features, standardize_scores
from .. import ssa_parallel


class CachedDecoder:
    """Call prefill(ids), then step(one_token); each returns next-token logits.

    Caller owns eval mode and no_grad. The cache is per unpadded equal-length batch.
    No model parameter, configuration, or training flag is changed.
    """
    def __init__(self, model, *, backend='sdpa'):
        if type(model) is not LocalLM or model.architecture not in ('ssa', 'transformer'):
            raise ValueError('Caching supports native LocalLM SSA/Transformer only')
        if backend not in ('sdpa', 'native_flex'):
            raise ValueError('Unknown cached attention backend')
        if backend == 'native_flex' and model.architecture != 'ssa':
            raise ValueError('native_flex cached attention supports SSA only')
        self.backend = backend
        self.model, self.reader = model, model.reader
        self.cfg, self.ssa = model.reader.cfg, model.architecture == 'ssa'
        c = self.cfg
        if self.ssa:
            if (c.position_mode != 'original' or c.evict_mode != 'learned'
                    or c.evict_delay or c.score_ema or c.mem_chunks < 1):
                raise ValueError('Caching requires original-position plain learned SSA')
        elif c.input_conv_width or c.attention_mode != 'standard':
            raise ValueError('Caching requires standard Transformer without input convolution')
        self.kv = []
        self.ids = None

    def _check_contiguous(self):
        for layer, pair in enumerate(self.kv):
            for name, tensor in zip('KV', pair):
                if not tensor.is_contiguous():
                    raise RuntimeError(f'Non-contiguous {name} cache at layer {layer}')

    def _context(self, ids):
        if any(module.training for module in self.model.modules()) or torch.is_grad_enabled():
            raise ValueError('CachedDecoder requires model.eval() and torch.no_grad()')
        if self.backend == 'native_flex' and ids.device.type != 'cuda':
            raise ValueError('native_flex cached attention requires CUDA inputs')
        precision = getattr(self.model, 'evaluation_precision', 'float32')
        if precision not in ('float32', 'bfloat16'):
            raise ValueError('Unsupported evaluation precision')
        if precision == 'bfloat16':
            if ids.device.type != 'cuda':
                raise ValueError('bfloat16 evaluation requires CUDA inputs')
            return torch.autocast('cuda', dtype=torch.bfloat16)
        return nullcontext()

    def _gather(self, values, indices):
        return values.gather(2, indices[:, None, :, None].expand(
            -1, values.shape[1], -1, values.shape[-1]))

    def _wanted(self):
        b, length = self.ids.shape
        c = self.cfg
        if self.ssa:
            chunk = length // c.chunk_size
            start = max(0, chunk - c.window_chunks) * c.chunk_size
            memory = (self.order[:, :, None] * c.chunk_size +
                      torch.arange(c.chunk_size, device=self.ids.device)).flatten(1)
        else:
            window = getattr(c, 'attention_window', 0)
            start = max(0, length - (window - 1)) if window else 0
            memory = self.ids.new_empty(b, 0)
        recent = torch.arange(start, length, device=self.ids.device).expand(b, -1)
        return torch.cat([memory, recent], 1)

    def _prune(self):
        wanted = self._wanted().sort(1).values
        indices = torch.searchsorted(self.positions.contiguous(), wanted.contiguous())
        self.kv = [tuple(self._gather(t, indices) for t in pair) for pair in self.kv]
        self.positions = wanted
        self._check_contiguous()

    def _admit(self):
        c, ids = self.cfg, self.ids
        k = ids.shape[1] // c.chunk_size - 1
        if k < c.window_chunks:
            return
        candidate = ids.new_full((ids.shape[0], 1), k - c.window_chunks)
        full = torch.cat([self.order, candidate], 1)
        scorer = self.model.scorer
        # The decision after chunk k uses its COMPLETE raw embeddings. A partial
        # final chunk's speculative padded decision is never committed.
        def embed(chunks):
            pos = chunks[:, :, None] * c.chunk_size + torch.arange(c.chunk_size, device=ids.device)
            return self.reader.tok(ids.gather(1, pos.flatten(1))).view(
                ids.shape[0], chunks.shape[1], c.chunk_size, c.d_model)
        window = torch.arange(k - c.window_chunks + 1, k + 1, device=ids.device).expand(ids.shape[0], -1)
        if scorer.mode != 'rescore':      # the candidate's lifelong score, set as it leaves the window
            self.table[:, k - c.window_chunks] = (chunk_scores(scorer, embed(candidate))[:, 0]
                if scorer.mode == 'chunk' else
                scorer(embed(self.order), embed(candidate), embed(window), cand_seg=True)[:, -1])
        if self.order.shape[1] < c.mem_chunks:
            self.order = full
            return
        if scorer.mode != 'rescore':
            scores = self.table.gather(1, full)
        else:
            kw = {'slate_pos': full.float() / 1024.0} if scorer.posf is not None else {}
            scores = scorer(embed(self.order), embed(candidate), embed(window), **kw)
        if c.score_norm:
            scores = standardize_scores(scores)
        drop = scores.argmin(1)
        keep = torch.arange(c.mem_chunks, device=ids.device).expand(ids.shape[0], -1)
        self.order = full.gather(1, keep + (keep >= drop[:, None]).long())

    def prefill(self, ids, *, return_all_logits=False):
        if ids.ndim != 2 or min(ids.shape) < 1:
            raise ValueError('prefill requires a nonempty rank-two token batch')
        c = self.cfg
        self.ids, self.kv = ids, []
        self.positions = torch.arange(ids.shape[1], device=ids.device).expand(ids.shape[0], -1)
        handles = []
        def capture(attn):
            def hook(module, inputs, output):
                q, k, v = output.view(ids.shape[0], -1, 3, c.n_heads,
                                      c.d_model // c.n_heads).permute(2, 0, 3, 1, 4)
                if self.ssa:
                    k, v = attn.storage(k, v)
                self.kv.append((k[:, :, :ids.shape[1]].clone(), v[:, :, :ids.shape[1]].clone()))
            return hook
        with self._context(ids):
            try:
                for block in self.reader.blocks:
                    handles.append(block.attn.qkv.register_forward_hook(capture(block.attn)))
                if self.ssa:
                    result = self.model(ids, return_aux=True)
                    logits, membership = result[:2]
                    n = min(c.mem_chunks, max(0, (ids.shape[1] - 1) // c.chunk_size - c.window_chunks))
                    self.order = membership.residents[:, -1, :n].clone()
                    if self.model.scorer.mode != 'rescore':   # residents' entry scores, as the sweep saw them
                        table = entry_table(self.model.scorer, frozen_features(self.reader, ids, 'tokens'),
                                            c, membership)
                        self.table = F.pad(table.float(), (0, c.max_seq_len // c.chunk_size + 1 - table.size(1)))
                    if ids.shape[1] % c.chunk_size == 0:
                        self._admit()
                else:
                    logits = self.model(ids)
            finally:
                for handle in handles:
                    handle.remove()
            self._prune()
            return logits if return_all_logits else logits[:, -1].clone()

    def _flex_geometry(self, wanted, memory):
        length = self.ids.shape[1]
        padded = ((length + self.cfg.chunk_size - 1) // self.cfg.chunk_size) * self.cfg.chunk_size
        # Block-mask construction may inspect the tail of its 128-token block.
        extent = ((padded + 127) // 128) * 128
        allowed = torch.zeros(wanted.shape[0], extent, dtype=torch.bool, device=wanted.device)
        allowed.scatter_(1, wanted, True)
        slots = wanted.new_full((wanted.shape[0], extent), -1)
        slot_ids = torch.arange(self.order.shape[1], device=wanted.device).repeat_interleave(
            self.cfg.chunk_size).expand(wanted.shape[0], -1)
        slots.scatter_(1, memory, slot_ids)

        def mask_mod(b, h, qi, ki):
            return allowed[b, ki]

        mask = ssa_parallel._compiled_create_block_mask(
            mask_mod, wanted.shape[0], None, 64, padded, device=wanted.device, BLOCK_SIZE=128)
        return padded, slots, mask, (length - 1) % 64

    def _native_flex(self, q, keys, values, wanted, geometry):
        padded, slots, mask, lane = geometry
        b, h, _, d = q.shape
        # The sole live query occupies its original lane within a 64-row tile.
        # Other query rows are scratch; they share this row's legal keys and are
        # discarded. K/V holes remain masked at their original absolute positions.
        queries = q.new_zeros(b, h, 64, d)
        queries[:, :, lane:lane + 1] = q
        indices = wanted[:, None, :, None].expand(b, h, -1, d)
        full_k = keys.new_zeros(b, h, padded, d).scatter_(2, indices, keys)
        full_v = values.new_zeros(b, h, padded, d).scatter_(2, indices, values)
        qseg = (torch.einsum('bhld,mhd->bhlm', queries,
                            self.reader.seg.view(self.cfg.mem_chunks, h, d)) / d ** .5
                if self.cfg.seg_bias else None)

        def mk_mod(u):
            def score_mod(score, b, h, qi, ki):
                slot = slots[b, ki]
                sc = slot.clamp(min=0)
                if qseg is not None:
                    bias = qseg[b, h, qi, sc]
                    if u is not None:
                        bias = bias + u[b, sc]
                elif u is not None:
                    bias = u[b, sc]
                else:
                    return score
                return torch.where(slot >= 0, score + bias, score)
            return score_mod

        attend = ssa_parallel._compiled_flex_attention
        kw = dict(block_mask=mask, kernel_options=ssa_parallel._FLEX_TILES)
        if padded // self.cfg.chunk_size > self.cfg.window_chunks + self.cfg.mem_chunks:
            # token_step's no_grad path still uses the uncentered STE reader.
            # Its forward weights (1-d)+d are one: mirror log(1), both native
            # Flex calls and the LSE correction rather than simplifying them.
            u = torch.log(queries.new_ones(b, self.cfg.mem_chunks))
            out, lse_u = attend(queries, full_k, full_v, score_mod=mk_mod(u),
                                return_lse=True, **kw)
            lse0 = attend(queries, full_k, full_v, score_mod=mk_mod(torch.zeros_like(u)),
                          return_lse=True, **kw)[1]
            out = out * torch.exp(lse_u - lse0).to(out.dtype).unsqueeze(-1)
        else:
            out = attend(queries, full_k, full_v, score_mod=mk_mod(None), **kw)
        return out[:, :, lane:lane + 1].clone()

    def step(self, token):
        if self.ids is None or token.shape != (self.ids.shape[0], 1):
            raise ValueError('step requires prefill followed by one token per row')
        with self._context(token):
            self._check_contiguous()
            c, r = self.cfg, self.reader
            position = self.ids.shape[1]
            if not self.ssa and position >= c.max_seq_len:
                raise ValueError('sequence exceeds Transformer max_seq_len')
            self.ids = torch.cat([self.ids, token], 1)
            self.positions = torch.cat([self.positions, token.new_full(token.shape, position)], 1)
            x = r.tok(token) if self.ssa else r.tok_emb(token)
            # _wanted uses the next chunk after a complete chunk; the current
            # query must still use the PRE-admission residents and local window.
            if self.ssa:
                start = max(0, position // c.chunk_size - c.window_chunks) * c.chunk_size
                memory = (self.order[:, :, None] * c.chunk_size +
                          torch.arange(c.chunk_size, device=token.device)).flatten(1)
                recent = torch.arange(start, position + 1, device=token.device).expand(token.shape[0], -1)
                wanted = torch.cat([memory, recent], 1)
            else:
                wanted = self.positions
            indices = torch.searchsorted(self.positions.contiguous(), wanted.contiguous())
            geometry = self._flex_geometry(wanted, memory) if self.backend == 'native_flex' else None
            for i, block in enumerate(r.blocks):
                attn = block.attn
                y = block.n1(x) if self.ssa else block.attn_norm(x)
                q, k, v = attn.qkv(y).view(token.shape[0], 1, 3, c.n_heads,
                                           c.d_model // c.n_heads).permute(2, 0, 3, 1, 4)
                if self.ssa:
                    k, v = attn.storage(k, v)
                old_k, old_v = self.kv[i]
                self.kv[i] = (torch.cat([old_k, k], 2), torch.cat([old_v, v], 2))
                keys, values = (self._gather(t, indices) for t in self.kv[i])
                # SSA native parallel path uses embedding dtype for RoPE tables;
                # Transformer uses the projection dtype under autocast.
                dtype = x.dtype if self.ssa else q.dtype
                cos, sin = rope_tables(wanted, q.shape[-1], c.rope_theta, dtype)
                keys = apply_rope(keys, cos[:, None], sin[:, None])
                cos, sin = rope_tables(token.new_tensor([position]), q.shape[-1], c.rope_theta, dtype)
                q = apply_rope(q, cos, sin)
                if geometry is not None:
                    out = self._native_flex(q, keys, values, wanted, geometry)
                else:
                    bias = None
                    if self.ssa and c.seg_bias and self.order.shape[1]:
                        # Keep native CUDA's additive slot logits under BF16.
                        seg = r.seg[:self.order.shape[1]].view(-1, c.n_heads, q.shape[-1])
                        qseg = torch.einsum('bhld,mhd->bhlm', q, seg) / q.shape[-1] ** .5
                        bias = F.pad(qseg.repeat_interleave(c.chunk_size, -1),
                                     (0, wanted.shape[1] - memory.shape[1])).float()
                    scale = 1. if self.ssa else c.attention_multiplier
                    out = F.scaled_dot_product_attention(q, keys, values, attn_mask=bias,
                                                         scale=scale / q.shape[-1] ** .5)
                x = x + attn.out(out.transpose(1, 2).reshape(token.shape[0], 1, c.d_model))
                x = x + block.ffn(block.n2(x) if self.ssa else block.ffn_norm(x))
            logits = F.linear(r.norm(x), r.tok.weight if self.ssa else r.tok_emb.weight)[:, -1]
            if self.ssa and self.ids.shape[1] % c.chunk_size == 0:
                self._admit()
            self._prune()
            return logits


def cached_greedy_generate(model, input_ids, *, max_new_tokens, context_limit, device,
                           attention_mask=None, backend='sdpa'):
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError('max_new_tokens must be a positive integer')
    if type(context_limit) is not int or context_limit < 1:
        raise ValueError('context_limit must be a positive integer')
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    if ids.ndim == 1:
        ids = ids[None]
    if ids.ndim != 2 or min(ids.shape) < 1:
        raise ValueError('input_ids must be a nonempty rank-two batch')
    if ids.shape[1] + max_new_tokens > context_limit:
        raise ValueError('Prompt plus generation exceeds context_limit; truncation is forbidden')
    if attention_mask is not None:
        mask = torch.as_tensor(attention_mask, dtype=torch.bool, device=device)
        if mask.shape != ids.shape or not mask.all():
            raise ValueError('Caching requires unpadded, fully valid prompts')
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            cache = CachedDecoder(model, backend=backend)
            logits = cache.prefill(ids)
            for i in range(max_new_tokens):
                token = logits.argmax(-1, keepdim=True)
                ids = torch.cat([ids, token], 1)
                if i + 1 < max_new_tokens:
                    logits = cache.step(token)
    finally:
        for module, training in modes:
            module.training = training
    return {'sequences': ids, 'strategy': 'native_prefill_cached_decode',
            'attention_backend': backend,
            'demonstrates_bounded_inference_allocation': False}


def verified_cached_greedy_generate(model, input_ids, *, max_new_tokens, context_limit,
                                   device, attention_mask=None):
    """Draft with SDPA K/V, accept only native greedy tokens at fixed padded shape.

    SSA pads prefixes to C tokens. A verifier may predict through that boundary,
    but its INPUT must remain within the original padded length. Consequently
    every checked logit has the same native tensor shapes as sequential greedy.
    Exactness requires deterministic native eval and causal independence from
    masked future tokens; this is not a claim of arbitrary-kernel bitwise parity.
    """
    if type(model) is not LocalLM or model.architecture != 'ssa':
        raise ValueError('Verified cached generation supports native SSA only')
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError('max_new_tokens must be a positive integer')
    if type(context_limit) is not int or context_limit < 1:
        raise ValueError('context_limit must be a positive integer')
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    if ids.ndim == 1:
        ids = ids[None]
    if ids.ndim != 2 or min(ids.shape) < 1:
        raise ValueError('input_ids must be a nonempty rank-two batch')
    if ids.shape[1] + max_new_tokens > context_limit:
        raise ValueError('Prompt plus generation exceeds context_limit; truncation is forbidden')
    if attention_mask is not None:
        mask = torch.as_tensor(attention_mask, dtype=torch.bool, device=device)
        if mask.shape != ids.shape or not mask.all():
            raise ValueError('Caching requires unpadded, fully valid prompts')
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    remaining = max_new_tokens
    checks = mismatches = drafted = 0
    prefills = 1
    try:
        with torch.no_grad():
            cache = CachedDecoder(model, backend='sdpa')
            logits = cache.prefill(ids)
            c = cache.cfg.chunk_size
            while remaining:
                length = ids.shape[1]
                count = min(remaining, (-length) % c + 1)
                proposals = []
                for j in range(count):
                    token = logits.argmax(-1, keepdim=True)
                    proposals.append(token)
                    if j + 1 < count:
                        logits = cache.step(token)
                draft = torch.cat(proposals, 1)
                drafted += count
                verifier = CachedDecoder(model, backend='sdpa')
                all_logits = verifier.prefill(torch.cat([ids, draft[:, :-1]], 1),
                                              return_all_logits=True)
                native = all_logits[:, length - 1:length + count - 1].argmax(-1)
                del all_logits
                checks += 1
                prefills += 1
                wrong = (native != draft).any(0).nonzero().flatten()
                if wrong.numel():
                    first = int(wrong[0])
                    accepted = torch.cat([draft[:, :first], native[:, first:first + 1]], 1)
                    mismatches += 1
                else:
                    accepted = draft
                ids = torch.cat([ids, accepted], 1)
                remaining -= accepted.shape[1]
                if remaining:
                    if wrong.numel():
                        cache = CachedDecoder(model, backend='sdpa')
                        logits = cache.prefill(ids)
                        prefills += 1
                    else:
                        cache = verifier
                        logits = cache.step(accepted[:, -1:])
    finally:
        for module, training in modes:
            module.training = training
    return {'sequences': ids, 'strategy': 'native_verified_cached_decode',
            'attention_backend': 'sdpa_draft_native_verifier',
            'native_verification_calls': checks, 'native_prefill_calls': prefills,
            'draft_mismatches': mismatches, 'drafted_tokens_per_row': drafted,
            'demonstrates_bounded_inference_allocation': False}
