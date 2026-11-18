"""Configuration/accounting checks; official CUDA kernels require a separate preflight."""
from dataclasses import replace
import importlib.util

import pytest
import torch


def api():
    assert importlib.util.find_spec('needle_task.slm.thesis_backbones'), 'Thesis backbone adapter is missing'
    from needle_task.slm import thesis_backbones
    return thesis_backbones


def config(*, layer_types=('gdn',) * 24, attention=None, **changes):
    t = api()
    values = dict(source_commit=t.HOLA_COMMIT, layer_types=layer_types, hidden_size=1024,
        intermediate_size=2816, vocab_size=32000, max_position_embeddings=2048,
        num_heads=4, head_dim=256, expand_v=1., use_gate=True, conv_size=4,
        norm_eps=1e-6, initializer_range=.02, tie_word_embeddings=True,
        allow_neg_eigval=False, attention=attention)
    return t.BackboneConfig(**(values | changes))


def test_missing_or_unknown_fields_fail():
    t = api()
    with pytest.raises(TypeError):
        t.BackboneConfig()
    with pytest.raises(TypeError):
        config(guessed_ratio=3)


@pytest.mark.parametrize('changes', [dict(source_commit='main'), dict(layer_types=()),
    dict(layer_types=('gdn', 'ssa')), dict(layer_types=['gdn']), dict(head_dim=257),
    dict(expand_v=1.001), dict(use_gate=1), dict(hidden_size=0), dict(norm_eps=float('nan'))])
def test_invalid_architecture_is_rejected(changes):
    with pytest.raises(ValueError):
        config(**changes)


def test_pure_gdn_is_cache_free_and_preserves_output_gate_choice():
    c = config(use_gate=False, num_heads=8, head_dim=128)
    kwargs = c.backend_kwargs()
    assert kwargs['attn'] is None and not kwargs['use_gdn_swa']
    assert kwargs['use_gate'] is False and kwargs['num_heads'] == 8
    assert kwargs['tie_word_embeddings'] is True
    assert not kwargs['use_cache']


def test_explicit_hybrid_placement_and_attention_contract():
    t = api()
    a = t.AttentionConfig(num_heads=16, num_kv_heads=4, qkv_bias=True, window_size=128, rope_theta=10000.)
    c = config(layer_types=('gdn', 'swa', 'gdn', 'gdn'), attention=a)
    assert c.backend_kwargs()['attn'] == dict(layers=[1], num_heads=16, num_kv_heads=4,
                                             qkv_bias=True, window_size=128, rope_theta=10000.)
    with pytest.raises(ValueError):
        replace(c, layer_types=('gdn', 'full', 'swa'))
    with pytest.raises(ValueError):
        replace(c, attention=replace(a, window_size=None))
    with pytest.raises(ValueError):
        replace(c, attention=replace(a, num_kv_heads=3))
    with pytest.raises(ValueError):
        replace(c, layer_types=('gdn',)*4)


def test_known_pinned_counts_and_gate_tying_deltas():
    c = config()
    assert c.parameter_count() == 366_763_200  # HOLA canonical minus 12,480 trainable + 96 frozen extras.
    assert replace(c, expand_v=2.25, intermediate_size=1984).parameter_count() == 399_923_904
    assert c.parameter_count() - replace(c, use_gate=False).parameter_count() == 24*1024*1024
    assert replace(c, tie_word_embeddings=False).parameter_count()-c.parameter_count() == 32000*1024


def test_hybrid_attention_parameters_against_real_torch_modules():
    t = api()
    a = t.AttentionConfig(num_heads=16, num_kv_heads=4, qkv_bias=True, window_size=None, rope_theta=10000.)
    c = config(layer_types=('gdn', 'full'), attention=a)
    with torch.device('meta'):
        modules = torch.nn.ModuleList([torch.nn.Linear(1024, out, bias=True) for out in (1024,256,256)]
                                     + [torch.nn.Linear(1024,1024,bias=False)])
    attn_count = sum(p.numel() for p in modules.parameters())
    common = 2*1024 + 3*1024*2816
    gdn_layer = (replace(c, layer_types=('gdn',), attention=None).parameter_count()-32000*1024-1024)
    assert c.parameter_count() == 32000*1024+1024+gdn_layer+common+attn_count


def test_payload_saturates_only_for_bounded_layers_and_requires_dtypes():
    t = api()
    a = t.AttentionConfig(num_heads=16, num_kv_heads=4, qkv_bias=False, window_size=128, rope_theta=10000.)
    c = config(layer_types=('gdn','swa'), attention=a)
    args = dict(batch_size=2, kv_dtype=torch.bfloat16, conv_dtype=torch.bfloat16, recurrent_dtype=torch.float32)
    short = c.state_payload(context=64, **args)
    long = c.state_payload(context=32000, **args)
    assert long['bytes']-short['bytes'] == 2*2*2*4*64*(128-64)
    assert long == c.state_payload(context=64000, **args)
    assert not long['measured']
    f = replace(c, layer_types=('gdn','full'), attention=replace(a,window_size=None))
    assert f.state_payload(context=64000, **args)['bytes'] > f.state_payload(context=32000, **args)['bytes']
    with pytest.raises(ValueError):
        c.state_payload(context=64, **(args | dict(recurrent_dtype=torch.bfloat16)))
    with pytest.raises(TypeError):
        c.state_payload(context=64)


def test_adapter_rejects_unresolved_dictionary_before_backend_import():
    with pytest.raises(TypeError, match='explicit BackboneConfig'):
        api().ThesisBackboneLM({})
