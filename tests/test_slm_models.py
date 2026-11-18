from dataclasses import asdict

import pytest
import torch

from needle_task.ssa import SSAConfig
from needle_task.transformer import TransformerConfig
from needle_task.slm.models import make_model, parameter_count, state_budget, solve_ff


def tiny(architecture='transformer'):
    base = dict(vocab_size=32, d_model=16, n_layers=2, n_heads=4,
                d_ff=32, max_seq_len=64, dropout=0.)
    if architecture == 'transformer':
        return dict(architecture=architecture, reader=asdict(TransformerConfig(**base)))
    return dict(architecture=architecture, reader=asdict(SSAConfig(**base, chunk_size=2,
                mem_chunks=2, window_chunks=1)), scorer=dict(dim=8, layers=1,
                age_gain=0., pos_feats=False))


@pytest.mark.parametrize('arch', ['transformer', 'ssa'])
def test_count_matches_real_graph_and_ff_solver(arch):
    cfg = tiny(arch)
    model = make_model(cfg)
    assert parameter_count(cfg)['total'] == sum(p.numel() for p in model.parameters())
    solved = solve_ff(cfg, parameter_count(cfg)['total'] + 400, multiple=8)
    assert solved['reader']['d_ff'] == 40
    ids = torch.randint(0, 32, (2, 13))
    logits = model(ids, attention_mask=torch.ones_like(ids, dtype=torch.bool))
    assert logits.shape == (2, 13, 32)
    logits.mean().backward()


def test_official_canonical_accounting_and_gdn_state():
    from needle_task.slm.models import official_config
    hola, gdn = official_config('hola'), official_config('gdn_state_matched')
    assert parameter_count(hola) == dict(total=366775776, trainable=366775680)
    assert state_budget(hola, context=2048)['bytes'] == 57336192
    assert state_budget(gdn, context=2048)['bytes'] == 57458688
    for cfg in (hola, gdn):
        solved = solve_ff(cfg, 400_000_000, multiple=64)
        assert abs(parameter_count(solved)['total'] - 400_000_000) < 2_400_000


def test_configuration_rejects_silent_options():
    cfg = tiny(); cfg['reader']['unknown'] = 1
    with pytest.raises(ValueError, match='fields'):
        make_model(cfg)
    cfg = tiny(); del cfg['reader']['dropout']
    with pytest.raises(ValueError, match='fields'):
        make_model(cfg)


def test_transformer_state_grows_and_ssa_state_is_fixed():
    for arch in ('transformer', 'ssa'):
        a, b = (state_budget(tiny(arch), context=n)['bytes'] for n in (128, 256))
        assert (b == 2*a) if arch == 'transformer' else (a == b)


def test_legacy_ssa_checkpoint_preserves_unrounded_kv_and_identity(tmp_path):
    import copy
    from needle_task.slm.evaluate import load_checkpoint_model
    explicit = tiny('ssa'); legacy = copy.deepcopy(explicit)
    del legacy['reader']['kv_dtype']
    reference = make_model(explicit).eval()
    path = tmp_path/'legacy.pt'
    torch.save(dict(config={'model':legacy, 'precision':'float32'}, model=reference.state_dict(),
                    step=1, tokens=64, identity='legacy-identity', provenance={}), path)
    restored, checkpoint = load_checkpoint_model(path)
    restored.eval()
    assert checkpoint['config']['model'] == legacy and 'kv_dtype' not in legacy['reader']
    assert checkpoint['identity'] == 'legacy-identity' and restored.reader.cfg.kv_dtype == 'float32'
    ids = torch.arange(12)[None]
    with torch.no_grad():
        torch.testing.assert_close(restored(ids), reference(ids), rtol=0, atol=0)
    assert parameter_count(legacy) == parameter_count(explicit)
    broken = copy.deepcopy(legacy); del broken['reader']['dropout']
    with pytest.raises(ValueError, match='dropout'):
        make_model(broken)
