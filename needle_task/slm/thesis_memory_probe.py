"""Strict inventories for implemented physical streaming caches, not dense masks.

Audited schemas cover StreamingTransformer and the pinned native pure-GDN/full/
SWA returned cache. Adding another model requires an explicit adapter; arbitrary
object traversal cannot prove complete coverage.
"""
import hashlib
import inspect
from pathlib import Path

import torch

from .thesis_memory import tensor_memory
from .thesis_streaming import LayerCache, StreamingCache, StreamingTransformer


_NATIVE_CACHE_SHA256 = 'ffe5d5ced218092bcd4a7d8e44ea6b2be93ef91dbf0631573183de56b43eab18'


def native_state_tensors(states, *, config, batch_size, context):
    """Validate the pinned pure-GDN/full/SWA returned-cache schema and expose tensors.

    This also accepts an explicitly exported sequence of layer dictionaries for
    schema tests. It does not certify their provenance or count model-side RoPE
    tables. Use native_cache_tensors for a live source-verified cache object.
    HOLA surprise-cache tuples, packed/ragged batches and FFN state are unsupported.
    """
    from .thesis_backbones import BackboneConfig
    if not isinstance(config, BackboneConfig):
        raise TypeError('An explicit pinned BackboneConfig is required')
    if type(batch_size) is not int or batch_size < 1 or type(context) is not int or context < 1:
        raise ValueError('Positive batch_size and consumed context are required')
    if not isinstance(states, (tuple, list)) or len(states) != len(config.layer_types):
        raise ValueError('A populated state for every configured layer is required')
    named = {}

    def add(name, tensor, shape, dtype=None):
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f'{name}: missing tensor or wrong shape')
        if not tensor.is_floating_point() or (dtype is not None and tensor.dtype != dtype):
            raise ValueError(f'{name}: unexpected state dtype')
        named[name] = tensor

    for i, (kind, state) in enumerate(zip(config.layer_types, states)):
        if not isinstance(state, dict) or set(state) != {'recurrent_state', 'attn_state', 'conv_state', 'ffn_state'}:
            raise ValueError('Missing/unknown state fields require an updated inventory')
        if state['ffn_state'] is not None:
            raise ValueError('FFN state is outside the audited graph')
        prefix = f'layers.{i}.'
        if kind == 'gdn':
            h, k = config.num_heads, config.head_dim
            v = int(k*config.expand_v)
            add(prefix+'recurrent_state', state['recurrent_state'], (batch_size, h, v, k), torch.float32)
            conv = state['conv_state']
            if state['attn_state'] is not None or not isinstance(conv, (tuple, list)) or len(conv) != 3:
                raise ValueError('Plain GDN requires exactly Q/K/V convolution states and no attention state')
            for name, tensor, width in zip(('q', 'k', 'v'), conv, (h*k, h*k, h*v)):
                add(prefix+'conv_state.'+name, tensor, (batch_size, width, config.conv_size))
        else:
            a = config.attention
            slots = context if kind == 'full' else min(context, a.window_size)
            width = a.num_kv_heads*(config.hidden_size//a.num_heads)
            kv = state['attn_state']
            if (state['recurrent_state'] is not None or state['conv_state'] is not None or
                    not isinstance(kv, (tuple, list)) or len(kv) != 2):
                raise ValueError('Attention requires exactly K/V tensors and no recurrent/convolution state')
            for name, tensor in zip(('key', 'value'), kv):
                add(prefix+name, tensor, (batch_size, slots, width))
    tensor_memory(named)
    return named


def native_cache_tensors(cache, *, config, batch_size, context):
    """Inventory a live pinned native cache, excluding model-side auxiliary tables.

    The original Cache class has legacy/new HF implementations behind the same
    iteration contract. Hash verification prevents another FLA fork being treated
    as this schema. Model/source/config verification remains the model adapter's
    responsibility. This never calls a model or substitutes a CPU implementation.
    """
    cls = type(cache)
    if cls.__module__ != 'fla.models.utils' or cls.__name__ not in ('Cache', 'FLACache', 'LegacyFLACache'):
        raise TypeError('Expected the pinned native FLA cache object')
    source = Path(inspect.getfile(cls))
    if hashlib.sha256(source.read_bytes()).hexdigest() != _NATIVE_CACHE_SHA256:
        raise ValueError('Native cache source differs from the audited HOLA revision')
    if cache.get_seq_length() != context:
        raise ValueError('Declared context differs from native cache cursor')
    return native_state_tensors(tuple(cache), config=config, batch_size=batch_size, context=context)


def streaming_state_tensors(adapter, cache):
    """Return existing KV and position tensors without cloning or trimming them.

    Require a populated cache: measuring an empty placeholder cannot certify a
    deployment budget. Python owner/cursor/batch metadata is not tensor storage.
    """
    if type(adapter) is not StreamingTransformer or type(cache) is not StreamingCache:
        raise TypeError('Unsupported deployment state; an audited cache adapter is required')
    if set(vars(cache)) != {'owner', 'layers', 'next_position', 'batch_size'}:
        raise ValueError('Unknown cache state requires an updated inventory')
    if cache.owner is not adapter._owner:
        raise ValueError('Cache owner does not match adapter')
    if (type(cache.next_position) is not int or cache.next_position < 1 or
            type(cache.batch_size) is not int or cache.batch_size < 1 or
            len(cache.layers) != len(adapter.model.blocks)):
        raise ValueError('A populated cache with every model layer is required')
    slots = cache.next_position
    if adapter.policy == 'tova':
        slots = min(slots, adapter.capacity)
    elif adapter.policy == 'swa_sinks':
        slots = min(slots, adapter.window + adapter.sinks)
    elif adapter.policy != 'full':
        raise ValueError('Unknown policy requires an updated inventory')
    named = {}
    for i, (layer, block) in enumerate(zip(cache.layers, adapter.model.blocks)):
        if type(layer) is not LayerCache or set(vars(layer)) != {'key', 'value', 'positions'}:
            raise ValueError('Unknown layer state requires an updated inventory')
        k, v, p = layer.key, layer.value, layer.positions
        if not all(isinstance(t, torch.Tensor) for t in (k, v, p)):
            raise TypeError('Every layer must expose real key/value/position tensors')
        shape = (cache.batch_size, block.attn.n_heads, slots, block.attn.head_dim)
        if (tuple(k.shape) != shape or v.shape != k.shape or
                tuple(p.shape) != (cache.batch_size, slots) or p.dtype != torch.int64 or
                not k.is_floating_point() or v.dtype != k.dtype or
                k.device != v.device or k.device != p.device):
            raise ValueError('KV/position shape, dtype or device differs from the serving schema')
        named.update({f'layers.{i}.{name}': getattr(layer, name)
                      for name in ('key', 'value', 'positions')})
    tensor_memory(named)  # Reject meta/sparse placeholders before returning an inventory.
    return named


def probe_streaming_memory(adapter, cache, *, recovery_index, replay_archive):
    """Measure separate real storage categories plus their alias-deduplicated union.

    Index/archive must be explicit tensor dictionaries; {} means absent. Callers
    inventory external files/services separately. Categories can alias, so their
    individual storage totals must not be summed as a unique-allocation total.
    This is a snapshot, not a peak or a claim about other caller-owned state.
    """
    active = streaming_state_tensors(adapter, cache)
    if not isinstance(recovery_index, dict) or not isinstance(replay_archive, dict):
        raise TypeError('Recovery index and replay archive must be explicit tensor mappings')
    groups = dict(weights=dict(adapter.model.named_parameters()),
                  buffers=dict(adapter.model.named_buffers()), active_state=active,
                  recovery_index=recovery_index, replay_archive=replay_archive)
    reports = {name: tensor_memory(tensors) for name, tensors in groups.items()}
    union = {f'{group}.{name}': tensor for group, tensors in groups.items()
             for name, tensor in tensors.items()}
    return dict(reports, all_named_tensors=tensor_memory(union),
                scope='Audited StreamingTransformer cache and explicitly supplied recovery tensors',
                next_position=cache.next_position, batch_size=cache.batch_size,
                policy=adapter.policy, prefill_convention=adapter.prefill_convention)
