"""Standalone inference reference with physical per-layer KV eviction."""
from dataclasses import dataclass, field
import math

import torch
import torch.nn.functional as F

from ..transformer import TransformerLM, rotate_half
from .thesis_attention import tova_keep_indices


@dataclass
class LayerCache:
    key: torch.Tensor                 # [B,H,K,D], already rotary encoded
    value: torch.Tensor               # [B,H,K,D]
    positions: torch.Tensor           # [B,K], original absolute positions


@dataclass
class StreamingCache:
    owner: object = field(repr=False)
    layers: list[LayerCache] = field(default_factory=list)
    next_position: int = 0
    batch_size: int | None = None

    def reset(self):
        self.layers.clear()
        self.next_position = 0
        self.batch_size = None


class StreamingTransformer:
    """Reuse TransformerLM weights; callers explicitly own and reset each cache.

All policy fields are mandatory: irrelevant sizes must be None. No padding,
ragged batches, training, input convolution, or nonstandard attention modes.
`window` includes the current token; `sinks` preserves the first S positions.
TOVA protects nothing and may evict the current token after using its value.
"""
    def __init__(self, model: TransformerLM, *, policy, capacity, window, sinks,
                 tie_break, prefill_convention):
        if not isinstance(model, TransformerLM):
            raise TypeError('model must be a TransformerLM')
        if model.conv is not None:
            raise ValueError('input convolution is unsupported')
        if any(b.attn.attention_mode != 'standard' for b in model.blocks):
            raise ValueError('only standard attention is supported')
        if policy not in ('full', 'swa_sinks', 'tova'):
            raise ValueError('policy must be full, swa_sinks, or tova')
        if tie_break not in ('evict_low_index', 'evict_high_index'):
            raise ValueError('tie_break must be evict_low_index or evict_high_index')
        if prefill_convention not in ('streaming', 'full_prefill_then_trim'):
            raise ValueError('unknown prefill convention')
        if policy == 'tova':
            if type(capacity) is not int or capacity < 0 or window is not None or sinks is not None:
                raise ValueError('tova requires nonnegative capacity and window=sinks=None')
        elif policy == 'swa_sinks':
            if capacity is not None or type(window) is not int or window < 1 or type(sinks) is not int or sinks < 0:
                raise ValueError('swa_sinks requires positive window, nonnegative sinks, capacity=None')
            if prefill_convention != 'streaming':
                raise ValueError('swa_sinks supports only the streaming prefill convention')
        elif any(x is not None for x in (capacity, window, sinks)):
            raise ValueError('full requires capacity=window=sinks=None')
        self.model, self.policy = model, policy
        self.capacity, self.window, self.sinks = capacity, window, sinks
        self.tie_break, self.prefill_convention = tie_break, prefill_convention
        self._owner = object()

    def new_cache(self):
        return StreamingCache(self._owner)

    def _validate(self, ids, cache, rank):
        if any(module.training for module in self.model.modules()):
            raise ValueError('model.eval() is required')
        if cache.owner is not self._owner:
            raise ValueError('cache owner does not match this adapter')
        if ids.ndim != rank or ids.dtype != torch.long or ids.numel() == 0:
            raise ValueError(f'input must be nonempty int64 rank {rank}')
        if ids.device != self.model.tok_emb.weight.device:
            raise ValueError('input and model devices must match')
        if cache.batch_size is not None and cache.batch_size != ids.shape[0]:
            raise ValueError('batch size changed; reset or use another cache')
        if cache.layers and len(cache.layers) != len(self.model.blocks):
            raise ValueError('cache layer count does not match model')

    @staticmethod
    def _qkv(attn, x, positions):
        b, length, _ = x.shape
        q, k, v = attn.qkv(x).view(b, length, 3, attn.n_heads, attn.head_dim).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        phase = positions.float()[..., None] * attn.rope.inv_freq
        phase = torch.cat((phase, phase), -1)[:, None]
        cos, sin = phase.cos().to(q.dtype), phase.sin().to(q.dtype)
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin, v

    def _retain(self, k, v, positions, last_attention, current):
        if self.policy == 'full':
            # qkv projections are views; cloning avoids retaining discarded Q storage.
            return LayerCache(k.clone(memory_format=torch.contiguous_format),
                              v.clone(memory_format=torch.contiguous_format), positions.clone())
        if self.policy == 'tova':
            indices = tova_keep_indices(last_attention, self.capacity,
                protected=torch.zeros_like(positions, dtype=torch.bool), tie_break=self.tie_break)
        else:
            keep = (positions < self.sinks) | (positions >= current - self.window + 1)
            indices = keep.nonzero(as_tuple=False)[:, 1].reshape(positions.shape[0], -1)
        gather = indices[:, None, :, None].expand(-1, k.shape[1], -1, k.shape[-1])
        return LayerCache(k.gather(2, gather), v.gather(2, gather), positions.gather(1, indices))

    @torch.no_grad()
    def step(self, input_ids, cache):
        """Consume one token per batch row, [B]; return logits [B,vocabulary]."""
        self._validate(input_ids, cache, 1)
        x = self.model.drop(self.model.tok_emb(input_ids[:, None]))
        positions = torch.full((input_ids.shape[0], 1), cache.next_position,
                               dtype=torch.long, device=x.device)
        layers = []
        for index, block in enumerate(self.model.blocks):
            attn = block.attn
            q, k, v = self._qkv(attn, block.attn_norm(x), positions)
            resident = positions
            if cache.layers:
                previous = cache.layers[index]
                k, v = torch.cat((previous.key, k), 2), torch.cat((previous.value, v), 2)
                resident = torch.cat((previous.positions, positions), 1)
            scores = (q @ k.transpose(-2, -1)) * (attn.attention_multiplier / math.sqrt(attn.head_dim))
            if self.policy == 'swa_sinks':
                valid = (resident < self.sinks) | (resident >= cache.next_position - self.window + 1)
                scores = scores.masked_fill(~valid[:, None, None], -torch.inf)
            probabilities = scores.softmax(-1)
            y = (probabilities @ v).transpose(1, 2).reshape_as(x)
            x = x + attn.out(y)
            x = x + block.ffn(block.ffn_norm(x))
            layers.append(self._retain(k, v, resident, probabilities[:, :, 0], cache.next_position))
        logits = F.linear(self.model.norm(x[:, 0]), self.model.tok_emb.weight)
        cache.layers, cache.batch_size = layers, input_ids.shape[0]
        cache.next_position += 1
        return logits

    @torch.no_grad()
    def prefill(self, input_ids, cache, *, return_all_logits=False):
        """Consume a nonempty prompt [B,T] into an EMPTY cache; return final [B,V].

        Streaming prefill evicts after each token. Full-prefill-then-trim uses
        dense causal attention, then trims each layer using its final query.
        The latter allocates prompt-sized KV and is not bounded prefill.
        Set return_all_logits=True to return [B,T,V] diagnostic output instead.
        """
        self._validate(input_ids, cache, 2)
        if type(return_all_logits) is not bool:
            raise ValueError('return_all_logits must be boolean')
        if cache.next_position or cache.layers:
            raise ValueError('prefill requires an empty cache')
        if self.prefill_convention == 'streaming':
            outputs = [] if return_all_logits else None
            for position in range(input_ids.shape[1]):
                last = self.step(input_ids[:, position], cache)
                if outputs is not None:
                    outputs.append(last)
            return torch.stack(outputs, 1) if outputs is not None else last
        b, length = input_ids.shape
        x = self.model.drop(self.model.tok_emb(input_ids))
        positions = torch.arange(length, device=x.device)[None].expand(b, -1)
        layers = []
        for block in self.model.blocks:
            attn = block.attn
            q, k, v = self._qkv(attn, block.attn_norm(x), positions)
            scale = attn.attention_multiplier / math.sqrt(attn.head_dim)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
            last = ((q[:, :, -1:] @ k.transpose(-2, -1)) * scale).softmax(-1)[:, :, 0]
            x = x + attn.out(y.transpose(1, 2).reshape_as(x))
            x = x + block.ffn(block.ffn_norm(x))
            layers.append(self._retain(k, v, positions, last, length - 1))
        hidden = x if return_all_logits else x[:, -1]
        logits = F.linear(self.model.norm(hidden), self.model.tok_emb.weight)
        cache.layers, cache.batch_size, cache.next_position = layers, b, length
        return logits

    def cache_bytes(self, cache):
        """Resident tensor payload and unique backing-storage bytes, not peak RAM."""
        if cache.owner is not self._owner:
            raise ValueError('cache owner does not match this adapter')
        payload, storages = 0, {}
        for layer in cache.layers:
            for tensor in (layer.key, layer.value, layer.positions):
                payload += tensor.numel() * tensor.element_size()
                storage = tensor.untyped_storage()
                storages[(tensor.device, storage.data_ptr())] = storage.nbytes()
        return {'payload_bytes': payload, 'storage_bytes': sum(storages.values())}
