"""Auditable CPU reference primitives.

These are operators, not model adapters or optimized sparse-attention kernels.
"""
import math

import torch


def _keep_highest(scores, capacity, protected, tie_break):
    if type(capacity) is not int or capacity < 0:
        raise ValueError('capacity must be a nonnegative integer')
    if protected.dtype != torch.bool or protected.shape != scores.shape:
        raise ValueError('protected must be boolean with the score shape')
    if (protected.sum(-1) > capacity).any():
        raise ValueError('protected entries exceed capacity')
    if tie_break not in ('evict_low_index', 'evict_high_index'):
        raise ValueError('tie_break must be evict_low_index or evict_high_index')
    scores = scores.masked_fill(protected, float('inf'))
    order = torch.arange(scores.shape[-1], device=scores.device)
    if tie_break == 'evict_low_index':
        order = order.flip(0)
    ranked = scores[..., order].argsort(dim=-1, descending=True, stable=True)
    return order[ranked[..., :capacity]].sort(-1).values


def tova_keep_indices(last_attention, capacity, *, protected, tie_break):
    """TOVA head-mean selection for ONE layer's current query, [B,H,K].

Return chronological cache-slot indices [B,min(capacity,K)], shared by all
KV heads. Call after attention/output, then gather K and V by these indices.
Canonical TOVA has all-false `protected`; sinks/self protection are variants.
"""
    if last_attention.ndim != 3 or last_attention.shape[1] == 0:
        raise ValueError('last_attention must have shape [B,H,K] with H > 0')
    if not last_attention.is_floating_point() or not torch.isfinite(last_attention).all() or (last_attention < 0).any():
        raise ValueError('last_attention must contain finite nonnegative probabilities')
    return _keep_highest(last_attention.mean(1), capacity, protected, tie_break)


def next_use_keep_indices(use_trace, resident_positions, capacity, *, after_event,
                         event_convention, protected, tie_break):
    """Offline trace heuristic: retain resident slots with nearest future use.

`use_trace[E,P]` is explicitly boolean, not raw attention. `after_event` names
the query already served; only later events count. E is the never-used-again
sentinel. No missing item is reloaded. This is not an LM-quality optimum.
"""
    if use_trace.dtype != torch.bool or use_trace.ndim != 2:
        raise ValueError('use_trace must be a boolean [events,positions] matrix')
    if event_convention != 'post_query':
        raise ValueError('only explicit post_query eviction is supported')
    events, positions = use_trace.shape
    if type(after_event) is not int or not 0 <= after_event < events:
        raise ValueError('after_event must identify a completed query event')
    if resident_positions.dtype != torch.long or resident_positions.ndim != 1:
        raise ValueError('resident_positions must be a one-dimensional int64 tensor')
    if (resident_positions < 0).any() or (resident_positions >= positions).any() or resident_positions.unique().numel() != resident_positions.numel():
        raise ValueError('resident_positions must be distinct valid trace positions')
    times = torch.arange(events, device=use_trace.device)[:, None]
    future = use_trace[:, resident_positions] & (times > after_event)
    next_event = torch.where(future, times, events).amin(0)
    return _keep_highest(-next_event.double(), capacity, protected, tie_break)


def _probabilities(q, k, valid, scale):
    logits = torch.einsum('bhd,bhnd->bhn', q, k) * scale
    valid = torch.broadcast_to(valid, logits.shape)
    # Empty causal prefixes contribute zero; avoid all-minus-inf softmax NaNs.
    masked = logits.masked_fill(~valid, -torch.inf)
    masked = torch.where(valid.any(-1, keepdim=True), masked, torch.zeros_like(masked))
    return masked.softmax(-1).masked_fill(~valid, 0)


def nsa_reference_step(q, compressed_k, compressed_v, selection_k, selection_v,
                       window_k, window_v, gates, *, compression_end_positions,
                       compression_to_selection, query_position, selection_block_size,
                       selected_blocks, window_size, forced_blocks, tie_break,
                       attention_scale, selection_scale):
    """NSA's three-branch mathematical operator for one query (not a full model).

q: [B,Hq,Dk]; each K/V: [B,Hkv,N,Dk/Dv]; gates: [B,Hq,3] in cmp/slc/win
order, supplied AFTER sigmoid. Raw branches use original token positions.
Compressed K/V are supplied by a caller-owned causal learned compressor;
`compression_end_positions[C]` declares their latest input dependencies.
`compression_to_selection[S,C]` explicitly maps compressed probabilities to
block scores (paper Eq.9); this operator never invents its boundary alignment.
`forced_blocks[B,Hkv,S]` counts within the selection budget. All query heads
of each contiguous GQA group share blocks (Eq.10). `window_size` counts the
current token. Return output [B,Hq,Dv] and selected block indices [B,Hkv,n].

Scales are separate because printed Eq.8 omits Eq.2's sqrt(Dk) scaling. Hard
ranking has no gradient; compressed attention still trains its representations.
No positional encoding, compressor/gate network, dropout, or cache is supplied.
"""
    if q.ndim != 3 or selection_k.ndim != 4:
        raise ValueError('q and keys must have shapes [B,Hq,Dk] and [B,Hkv,T,Dk]')
    b, hq, dk = q.shape
    _, hkv, length, _ = selection_k.shape
    if min(b, hq, dk, hkv, length) < 1 or hq % hkv:
        raise ValueError('positive dimensions and an integer GQA head ratio are required')
    if any(type(n) is not int or n < 1 for n in (selection_block_size, window_size)) or type(selected_blocks) is not int or selected_blocks < 0:
        raise ValueError('block/window sizes must be positive; selected_blocks must be nonnegative')
    if type(query_position) is not int or not 0 <= query_position < length:
        raise ValueError('query_position must identify an available raw token')
    if any(not math.isfinite(s) or s <= 0 for s in (attention_scale, selection_scale)):
        raise ValueError('attention and selection scales must be finite and positive')
    if compressed_k.ndim != 4 or compressed_v.ndim != 4 or selection_v.ndim != 4:
        raise ValueError('all KV tensors must be rank four')
    count, dv = compressed_k.shape[2], selection_v.shape[-1]
    for k, v, n in ((compressed_k, compressed_v, count), (selection_k, selection_v, length), (window_k, window_v, length)):
        if k.shape != (b, hkv, n, dk) or v.shape != (b, hkv, n, dv):
            raise ValueError('KV shapes must agree on batch, heads, length and dimensions')
    if compression_end_positions.dtype != torch.long or compression_end_positions.shape != (count,) or (compression_end_positions < 0).any() or (compression_end_positions >= length).any():
        raise ValueError('compression_end_positions must be valid int64 token positions')
    blocks = math.ceil(length / selection_block_size)
    if compression_to_selection.shape != (blocks, count) or not torch.isfinite(compression_to_selection).all() or (compression_to_selection < 0).any():
        raise ValueError('compression_to_selection must be finite nonnegative [blocks,compressed]')
    if gates.shape != (b, hq, 3) or not torch.isfinite(gates).all() or ((gates < 0) | (gates > 1)).any():
        raise ValueError('gates must have shape [B,Hq,3] and values in [0,1]')
    if forced_blocks.shape != (b, hkv, blocks) or forced_blocks.dtype != torch.bool:
        raise ValueError('forced_blocks must be boolean [B,Hkv,blocks]')
    available = query_position // selection_block_size + 1
    if forced_blocks[..., available:].any():
        raise ValueError('forced_blocks cannot include future blocks')
    tensors = (q, compressed_k, compressed_v, selection_k, selection_v, window_k, window_v, gates)
    if any(not t.is_floating_point() or not torch.isfinite(t).all() for t in tensors):
        raise ValueError('Q, KV and gates must be finite floating tensors')
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, ck, cv, sk, sv, wk, wv, gates = (t.to(dtype) for t in tensors)
    group = hq // hkv
    expand = lambda x: x.repeat_interleave(group, dim=1)
    ck, cv = expand(ck), expand(cv)
    valid = compression_end_positions <= query_position
    probabilities = _probabilities(q, ck, valid, attention_scale)
    compressed = torch.einsum('bhn,bhnv->bhv', probabilities, cv)
    importance = _probabilities(q, ck, valid, selection_scale)
    importance = importance @ compression_to_selection.to(dtype).T
    importance = importance.reshape(b, hkv, group, blocks).sum(2)
    chosen = _keep_highest(importance[..., :available], min(selected_blocks, available),
                          forced_blocks[..., :available], tie_break)
    positions = (chosen[..., None] * selection_block_size + torch.arange(selection_block_size, device=q.device)).flatten(-2)
    valid = expand(positions <= query_position)
    def gather(x):
        indices = positions.clamp_max(length - 1)[..., None].expand(*positions.shape, x.shape[-1])
        return expand(x.gather(2, indices))
    weights = _probabilities(q, gather(sk), valid, attention_scale)
    selected = torch.einsum('bhn,bhnv->bhv', weights, gather(sv))
    start = max(0, query_position + 1 - window_size)
    wk, wv = expand(wk[:, :, start:query_position+1]), expand(wv[:, :, start:query_position+1])
    weights = _probabilities(q, wk, torch.ones(wk.shape[2], dtype=torch.bool, device=q.device), attention_scale)
    window = torch.einsum('bhn,bhnv->bhv', weights, wv)
    output = (torch.stack((compressed, selected, window), -1) * gates.unsqueeze(-2)).sum(-1)
    return output.to(tensors[0].dtype), chosen
