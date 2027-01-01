"""Second stage of the Qwen scorer retrofit, on the tiny random Qwen3 of test_qwen_ssa.py: a continuation loads its
parent's trained scorer onto the same frozen reader, trains only the scorer with every update hard and a new schedule,
resumes exactly, and refuses other parents; the production second stages change only what they declare; and a
checkpoint is scored with the model's stop token."""
import copy
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('transformers')
from needle_task.slm import qwen_retrofit as qr, qwen_retrofit_eval as qe
from needle_task.slm.config import fingerprint
from needle_task.slm.train import learning_rate, phase_options, train, validate_run
from test_qwen_retrofit import DATA, STAGE1, built, config_400m, run_config, weights  # noqa: F401 (weights is a fixture)
from test_qwen_retrofit_eval import STOP, Numbers, write_set


@pytest.fixture(scope='module')
def first(weights, tmp_path_factory):
    """A finished 6-update first-stage run with layout (2, 1): its config and checkpoint path."""
    root = tmp_path_factory.mktemp('first'); cfg = run_config(root, weights, 2, 1)
    train(cfg, root/'run', device='cpu')
    return cfg, root/'run/latest.pt'


def continuation(cfg, steps=8):
    out = copy.deepcopy(cfg)
    out.update(max_steps=steps); out['optimizer'].update(warmup_steps=2, lr=.005)
    out['protocol']['initialization'] = qr.CONTINUATION
    return out


def test_continuation_starts_from_the_trained_scorer_and_trains_only_it(weights, first, tmp_path):
    parent_cfg, path = first
    parent = torch.load(path, weights_only=False); cfg = continuation(parent_cfg)
    assert qr.is_qwen(cfg) and qr.is_continuation(cfg) and not qr.is_continuation(parent_cfg) and validate_run(cfg).soft_end == 0
    one = train(cfg, tmp_path/'one', device='cpu', init_checkpoint=path, stop_after=1)
    fresh = qr.scorer_state(built(weights, 2, 1))
    moved = lambda state, start: max((v - start[k]).abs().max().item() for k, v in state.items())
    lr = learning_rate(cfg['optimizer'], 1, 8)                                 # one AdamW update moves a weight by about lr
    assert one['history'][0]['lr'] == lr and 0 < moved(one['model'], parent['model']) < 2*lr < moved(one['model'], fresh)
    out = train(cfg, tmp_path/'full', device='cpu', init_checkpoint=path, expected_parent_sha256=__import__('needle_task.slm.data', fromlist=['file_hash']).file_hash(path))
    assert out['step'] == out['hard_steps'] == 8 and [r['phase'] for r in out['history']] == ['hard']*8
    assert [r['lr'] for r in out['history']] == [learning_rate(cfg['optimizer'], s, 8) for s in range(1, 9)]
    assert all(k.startswith('scorer.') for k in out['model']) and out[qr.KEY] == parent[qr.KEY]       # the same frozen reader
    assert any(not torch.equal(v, parent['model'][k]) for k, v in out['model'].items())
    assert out['provenance']['parent']['stage'] == 'finetune' and out['provenance']['parent']['config_identity'] == fingerprint(parent_cfg)
    train(cfg, tmp_path/'cut', device='cpu', init_checkpoint=path, stop_after=3)
    resumed = train(cfg, tmp_path/'cut', device='cpu', resume=True)
    assert all(torch.equal(v, out['model'][k]) for k, v in resumed['model'].items())


def test_continuation_refuses_a_missing_or_different_parent(weights, first, tmp_path):
    parent_cfg, path = first; cfg = continuation(parent_cfg)
    with pytest.raises(ValueError, match='starts from its parent checkpoint'):
        train(cfg, tmp_path/'none', device='cpu')
    for n, change in enumerate((lambda c: c.update(seed=8), lambda c: c.update(global_batch_tokens=c['context']*4),
                                lambda c: c['ssa_training'].update(sample_temp=.5), lambda c: c['optimizer'].update(weight_decay=.1),
                                lambda c: c['protocol'].pop('context_language_loss'))):
        bad = copy.deepcopy(cfg); change(bad)
        with pytest.raises(ValueError, match='A Qwen retrofit continuation requires'):
            train(bad, tmp_path/f'changed-{n}', device='cpu', init_checkpoint=path)
    unfinished = tmp_path/'unfinished.pt'; ck = torch.load(path, weights_only=False); ck['step'] -= 1; torch.save(ck, unfinished)
    with pytest.raises(ValueError, match='completed fine-tune'):
        train(cfg, tmp_path/'unfinished', device='cpu', init_checkpoint=unfinished)
    other = tmp_path/'other.pt'; ck = torch.load(path, weights_only=False); ck[qr.KEY]['reader_sha256'] = '0'*64; torch.save(ck, other)
    with pytest.raises(ValueError, match='different Qwen reader'):
        train(cfg, tmp_path/'other', device='cpu', init_checkpoint=other)
    second = tmp_path/'second'; train(cfg, second, device='cpu', init_checkpoint=path)
    with pytest.raises(ValueError, match='A Qwen retrofit continuation requires'):          # a continuation is not a parent
        train(continuation(cfg), tmp_path/'third', device='cpu', init_checkpoint=second/'latest.pt')


def changed(a, b, path=''):
    out = set()
    for key in {*a, *b}:
        x, y = a.get(key), b.get(key)
        out |= changed(x, y, path + key + '.') if isinstance(x, dict) and isinstance(y, dict) else ({path + key} if x != y else set())
    return out


@pytest.mark.parametrize('layout', STAGE1)
def test_second_stage_configs_change_only_what_they_declare(layout):
    id = f'hf/train/qwen3-1.7b-base/{layout}/stage2'
    parent, cfg = config_400m.chain(STAGE1[layout], DATA), config_400m.chain(id, DATA)
    assert config_400m.load(id)['parent'] == STAGE1[layout] and cfg['data'] == config_400m.resolve(config_400m.load(id)['args']['data'], DATA)
    assert changed(parent, cfg) == {'max_steps', 'data', 'optimizer.warmup_steps', 'wandb.name', 'protocol.initialization',
                                    'protocol.additional_budget', 'protocol.data_mode', 'protocol.phase_order', 'protocol.readout_updates'}
    schedule = validate_run(cfg); lr = lambda s: learning_rate(cfg['optimizer'], s, 6240)
    assert (schedule.soft_end, schedule.steps, config_400m.load(id)['readouts']) == (0, 6240, [1560, 6240])
    assert (lr(624), lr(6240)) == (1e-4, pytest.approx(0, abs=1e-20)) and lr(1560) == pytest.approx(9.330127e-5, rel=1e-6)
    assert [phase_options(cfg, schedule, s, s + 1, s)['sample_temp'] for s in (0, 128, 6239)] == [1., .99, .99**48]
    assert 6240*(cfg['global_batch_tokens']//cfg['context']) == 4*13*7680                    # four passes over the 99,840 fresh rows
    for change in (lambda c: c.update(max_steps=6240), lambda c: c['protocol'].update(initialization=qr.CONTINUATION), lambda c: c.update(seed=101)):
        bad = copy.deepcopy(parent); change(bad)
        with pytest.raises(ValueError, match='Expected a finished 1,560-update'): qr.continuation_config(bad, '/fresh/train')


def test_a_checkpoint_is_scored_with_the_model_stop_token(weights, first, tmp_path, monkeypatch):
    from transformers import GenerationConfig
    from needle_task.slm.data import file_hash
    _, path = first; model, _ = qe.load(path, device='cpu'); assert GenerationConfig.from_pretrained(weights).eos_token_id == STOP
    corpus, predictions, outputs = write_set(tmp_path/'set', model)
    test = dict(path=str(tmp_path/'set'), identity=corpus.identity, metric='ruler_string_match_all', max_new_tokens=6, source_context_limit=8192)
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', lambda *a, **k: Numbers())
    result = qe.score(path, file_hash(path), 6, test, 'vt-c8192-test', tmp_path/'out', device='cpu')
    assert result['stop_tokens'] == [STOP] and result['score_percent'] == 60. and result['step'] == 6 and result['label'] == 'vt-c8192-test'
    assert [json.loads(l)['prediction'] for l in (tmp_path/'out/vt-c8192-test.jsonl').read_text().splitlines()] == predictions
    with pytest.raises(ValueError, match='pinned hash'): qe.score(path, '0'*64, 6, test, 'x', tmp_path/'out', device='cpu')
    with pytest.raises(ValueError, match='expected update'): qe.score(path, file_hash(path), 5, test, 'x', tmp_path/'out', device='cpu')
