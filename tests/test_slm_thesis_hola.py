"""Canonical HOLA config and real tensor-schema tests, not CUDA substitutes."""
import ast
from dataclasses import replace
import os
from pathlib import Path

import pytest
import torch

from needle_task.slm.config import HOLA_COMMIT
from needle_task.slm.thesis_backbones import BackboneConfig
from needle_task.slm.thesis_hola import HOLAConfig, hola_state_tensors, validate_hola_call
from needle_task.slm.thesis_memory import tensor_memory


def config():
    base = BackboneConfig(HOLA_COMMIT, ('gdn', 'gdn'), 64, 128, 32, 256,
                          2, 32, 1., True, 4, 1e-6, .02, True, False, None)
    return HOLAConfig(base, window_size=5, block_size=4, pad_token_id=0,
                      bos_token_id=None, eos_token_id=None)


def prefill_function():
    if 'HOLA_ROOT' not in os.environ:
        pytest.skip('HOLA_ROOT (a HOLA checkout at the pinned commit) is unset; no native algorithm substituted')
    path = Path(os.environ['HOLA_ROOT'])/'fla/layers/gdn_swa_decode.py'
    tree = ast.parse(path.read_text())
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'betae_prefill_state')
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['betae_prefill_state']


def states(context):
    c = config(); b = c.backbone; out = []
    for _ in b.layer_types:
        k = torch.randn(2, 2, context, 32, dtype=torch.bfloat16)
        v = torch.randn_like(k); score = torch.randn(2, 2, context)
        window = prefill_function()(k, v, score, c.window_size, c.block_size, context)
        out.append(dict(recurrent_state=(torch.zeros(2, 2, 32, 32), *window),
            conv_state=tuple(torch.zeros(2, 64, 4, dtype=torch.bfloat16) for _ in range(3)),
            attn_state=None, ffn_state=None))
    return out


def test_configuration_preserves_canonical_method_with_explicit_geometry():
    kw = config().backend_kwargs()
    assert kw['use_gdn_swa'] and kw['gdn_swa_evict'] == 'betae'
    assert kw['gdn_swa_cache_norm'] == 'rms' and kw['gdn_swa_cache_kernel'] == 'sdpa'
    assert kw['gdn_swa_tau_freeze'] and kw['gdn_swa_tau_init'] == 1.
    assert kw['gdn_swa_gate_init'] == -4. and kw['gdn_swa_window'] == 5
    assert kw['gdn_swa_chunk'] == 4 and kw['pad_token_id'] == 0
    assert kw['intermediate_size'] == 128 and kw['attn'] is None
    with pytest.raises(ValueError, match='canonical'):
        replace(config(), backbone=replace(config().backbone, expand_v=2.))
    with pytest.raises(ValueError, match='positive'):
        replace(config(), block_size=0)


@pytest.mark.parametrize('context', [1, 3, 4, 11, 17])
def test_inventory_covers_exact_upstream_prefill_tuple_with_fixed_storage(context):
    tensors = hola_state_tensors(states(context), config=config(), batch_size=2, context=context)
    assert len(tensors) == 24  # nine recurrent/cache tensors plus three conv states per layer
    report = tensor_memory(tensors)
    # Per layer: S FP32 + two BF16 K/V banks + two FP32 score banks + int64 cursors + conv BF16.
    expected = 2 * (2*2*32*32*4 + 2*2*(5+4)*(32+32)*2 + 2*2*(5+4)*4 + 16 + 3*2*64*4*2)
    assert report['storage_bytes'] == expected
    assert tensors['layers.0.buffer_length'].item() == context % 4
    assert tensors['layers.0.position'].item() == context


def test_inventory_rejects_unrecognized_or_incomplete_cache():
    s = states(7)
    s[0]['recurrent_state'] = s[0]['recurrent_state'][:-1]
    with pytest.raises(ValueError, match='nine'):
        hola_state_tensors(s, config=config(), batch_size=2, context=7)
    s = states(7); s[0]['recurrent_state'][3].data = s[0]['recurrent_state'][3].bfloat16()
    with pytest.raises(ValueError, match='dtype'):
        hola_state_tensors(s, config=config(), batch_size=2, context=7)
    s = states(7); s[0]['recurrent_state'][-1].fill_(6)
    with pytest.raises(ValueError, match='cursor'):
        hola_state_tensors(s, config=config(), batch_size=2, context=7)
    s = states(7); s[0]['extra'] = torch.ones(3)
    with pytest.raises(ValueError, match='fields'):
        hola_state_tensors(s, config=config(), batch_size=2, context=7)


def test_call_contract_rejects_training_cache_and_multitoken_continuation():
    ids = torch.ones(2, 8, dtype=torch.long)
    validate_hola_call(ids, training=False, use_cache=True, has_past=False, attention_mask=None)
    with pytest.raises(ValueError, match='training'):
        validate_hola_call(ids, training=True, use_cache=True, has_past=False, attention_mask=None)
    with pytest.raises(ValueError, match='one token'):
        validate_hola_call(ids, training=False, use_cache=True, has_past=True, attention_mask=None)
    with pytest.raises(ValueError, match='unpadded'):
        validate_hola_call(ids, training=False, use_cache=True, has_past=False,
                           attention_mask=torch.zeros_like(ids))


def test_graph_count_imports_native_classes_outside_the_meta_device_context(monkeypatch):
    # torch._dynamo's first import runs tensor ops; under an active meta mode it re-enters itself.
    from types import SimpleNamespace
    from torch import nn
    from needle_task.slm import thesis_hola as mod
    devices = []
    class Config(SimpleNamespace):
        pass
    class Model(nn.Module):
        def __init__(self, cfg):
            super().__init__(); self.linear = nn.Linear(4, 4)
    def load(root):
        devices.append(torch.empty(1).device.type)
        return Path(root), Config, Model
    monkeypatch.setattr(mod, 'load_model_classes', load)
    monkeypatch.setattr(mod, 'install_native_precision', lambda reader, **kw: SimpleNamespace(manifest={}))
    result = mod.count_hola_graph(config(), source_root='/pinned/hola')
    assert devices[0] == 'cpu' and devices[-1] == 'meta'
    assert result['total'] == 20 and result['instantiated_device'] == 'meta'
