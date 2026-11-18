"""Physical cache inventories; no GPU allocation or throughput claim."""
import json

import pytest
import torch

from needle_task.slm.thesis_memory_probe import probe_streaming_memory, streaming_state_tensors
from needle_task.slm.thesis_streaming import StreamingTransformer
from needle_task.transformer import TransformerConfig, TransformerLM


def filled(policy='tova', length=8):
    model = TransformerLM(TransformerConfig(vocab_size=19, d_model=16, n_heads=2,
        n_layers=2, d_ff=24, dropout=0)).eval()
    adapter = StreamingTransformer(model, policy=policy,
        capacity=4 if policy == 'tova' else None,
        window=3 if policy == 'swa_sinks' else None,
        sinks=1 if policy == 'swa_sinks' else None,
        tie_break='evict_low_index', prefill_convention='streaming')
    cache = adapter.new_cache()
    adapter.prefill(torch.arange(length)[None] % 19, cache)
    return adapter, cache


@pytest.mark.parametrize('policy,expected', [('full', 2176), ('tova', 1088), ('swa_sinks', 1088)])
def test_real_cache_includes_positions_and_separates_archive(policy, expected):
    adapter, cache = filled(policy)
    report = probe_streaming_memory(adapter, cache,
        recovery_index={'summaries': torch.zeros(5, 3, dtype=torch.bfloat16)},
        replay_archive={'tokens': torch.arange(8)})
    # 2 layers * 4 or 8 slots * (2 * 16 FP32 KV values + one int64 position).
    assert report['active_state']['storage_bytes'] == expected
    assert report['recovery_index']['storage_bytes'] == 30
    assert report['replay_archive']['storage_bytes'] == 64
    assert report['buffers']['storage_bytes'] == 32  # Two 4-element FP32 RoPE buffers.
    assert report['weights']['storage_bytes'] > expected
    assert report['all_named_tensors']['storage_bytes'] == sum(
        report[group]['storage_bytes'] for group in
        ('active_state', 'weights', 'buffers', 'recovery_index', 'replay_archive'))
    json.dumps(report)


def test_archive_views_and_shared_index_are_not_counted_twice_in_union():
    adapter, cache = filled()
    backing = torch.arange(100)
    report = probe_streaming_memory(adapter, cache,
        recovery_index={'positions': backing[:3]}, replay_archive={'tokens': backing[:8]})
    assert report['recovery_index']['logical_bytes'] == 24
    assert report['replay_archive']['storage_bytes'] == 800
    base = probe_streaming_memory(adapter, cache, recovery_index={}, replay_archive={})
    assert report['all_named_tensors']['storage_bytes'] - base['all_named_tensors']['storage_bytes'] == 800


@pytest.mark.parametrize('corrupt', ['missing_layer', 'missing_key', 'unknown_state', 'wrong_positions',
                                    'wrong_occupancy', 'wrong_owner', 'empty', 'unsupported'])
def test_incomplete_or_unsupported_cache_fails_instead_of_underreporting(corrupt):
    adapter, cache = filled()
    if corrupt == 'missing_layer':
        cache.layers.pop()
    elif corrupt == 'missing_key':
        cache.layers[0].key = None
    elif corrupt == 'unknown_state':
        cache.extra_scores = torch.zeros(4)
    elif corrupt == 'wrong_positions':
        cache.layers[0].positions = cache.layers[0].positions.float()
    elif corrupt == 'wrong_occupancy':
        cache.layers[0].key = cache.layers[0].key[:, :, :2]
    elif corrupt == 'wrong_owner':
        cache.owner = object()
    elif corrupt == 'empty':
        cache = adapter.new_cache()
    else:
        adapter = adapter.model  # A dense model has no audited streaming state schema.
    with pytest.raises((TypeError, ValueError)):
        streaming_state_tensors(adapter, cache)


def test_recovery_stores_must_be_explicit_real_tensor_mappings():
    adapter, cache = filled()
    with pytest.raises(TypeError):
        probe_streaming_memory(adapter, cache, recovery_index=None, replay_archive={})
    with pytest.raises(ValueError, match='real dense'):
        probe_streaming_memory(adapter, cache,
            recovery_index={}, replay_archive={'tokens': torch.empty(8, device='meta')})


def test_inventory_keeps_views_alive_without_cloning_or_trimming():
    adapter, cache = filled()
    backing = torch.zeros(1, 2, 40, 8)
    cache.layers[0].key = backing[:, :, :4]
    named = streaming_state_tensors(adapter, cache)
    assert named['layers.0.key'] is cache.layers[0].key
    report = probe_streaming_memory(adapter, cache, recovery_index={}, replay_archive={})
    assert report['active_state']['logical_bytes'] == 1088
    assert report['active_state']['storage_bytes'] == 1088 + (40-4)*2*8*4


def native_fixture(kind='swa'):
    from needle_task.slm.thesis_backbones import AttentionConfig, BackboneConfig, HOLA_COMMIT
    config = BackboneConfig(source_commit=HOLA_COMMIT, layer_types=('gdn', kind),
        hidden_size=32, intermediate_size=64, vocab_size=19, max_position_embeddings=64,
        num_heads=2, head_dim=16, expand_v=1., use_gate=True, conv_size=4,
        norm_eps=1e-6, initializer_range=.02, tie_word_embeddings=True, allow_neg_eigval=False,
        attention=AttentionConfig(2, 1, False, 2 if kind == 'swa' else None, 10000.))
    states = [dict(recurrent_state=torch.zeros(1, 2, 16, 16),
                   conv_state=tuple(torch.zeros(1, 32, 4, dtype=torch.bfloat16) for _ in range(3)),
                   attn_state=None, ffn_state=None),
              dict(recurrent_state=None, conv_state=None, ffn_state=None,
                   attn_state=tuple(torch.zeros(1, 2 if kind == 'swa' else 5, 16,
                                                dtype=torch.bfloat16) for _ in range(2)))]
    return config, states


@pytest.mark.parametrize('kind,expected', [('full', 3136), ('swa', 2944)])
def test_native_schema_prices_fp32_recurrence_and_bf16_conv_kv(kind, expected):
    from needle_task.slm.thesis_memory import tensor_memory
    from needle_task.slm.thesis_memory_probe import native_state_tensors
    config, states = native_fixture(kind)
    measured = tensor_memory(native_state_tensors(states, config=config, batch_size=1, context=5))
    assert measured['storage_bytes'] == expected
    assert measured['tensors']['layers.0.recurrent_state']['dtype'] == 'torch.float32'


@pytest.mark.parametrize('corrupt', ['missing', 'extra', 'wrong_dtype', 'short_conv', 'ffn', 'hola'])
def test_native_schema_rejects_missing_or_out_of_scope_state(corrupt):
    from needle_task.slm.thesis_memory_probe import native_state_tensors
    config, states = native_fixture()
    if corrupt == 'missing':
        states[0]['recurrent_state'] = None
    elif corrupt == 'extra':
        states[0]['unknown'] = torch.zeros(1)
    elif corrupt == 'wrong_dtype':
        states[0]['recurrent_state'] = states[0]['recurrent_state'].bfloat16()
    elif corrupt == 'short_conv':
        states[0]['conv_state'] = states[0]['conv_state'][:2]
    elif corrupt == 'ffn':
        states[0]['ffn_state'] = torch.zeros(1)
    else:
        states[0]['recurrent_state'] = (states[0]['recurrent_state'], torch.zeros(8))
    with pytest.raises((TypeError, ValueError)):
        native_state_tensors(states, config=config, batch_size=1, context=5)


def test_native_object_requires_pinned_cache_source_not_a_dense_model():
    from needle_task.slm.thesis_memory_probe import native_cache_tensors
    config, _ = native_fixture()
    adapter, _ = filled()
    with pytest.raises((TypeError, ValueError)):
        native_cache_tensors(adapter.model, config=config, batch_size=1, context=5)
