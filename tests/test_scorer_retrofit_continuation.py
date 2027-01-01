"""Continuation of a finished scorer-retrofit run: the plan accepts the retrofit run as parent, the
trained scorer and the frozen reader are loaded, every update is hard, only the scorer moves, the hard-update
counter and the schedule start again, an interrupted run resumes to the same weights, and the production configs
change only what they declare."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from needle_task.slm import scorer_retrofit as sr
from needle_task.slm.data import file_hash
from needle_task.slm.models import make_model
from needle_task.slm.posttrain import build_posttraining
from needle_task.slm.train import learning_rate, phase_options, train, validate_run
from test_scorer_retrofit import C, DATA, changed, corpus, mark, parent, retrofit_spec  # noqa: F401 (parent is a fixture)

part = lambda state, owner: {k: v for k, v in state.items() if k.startswith(owner+'.')}


@pytest.fixture(scope='module')
def retrofit(parent, tmp_path_factory):
    """A finished 6-update retrofit run with layout (2, 1): its root, config, final checkpoint and plan entry."""
    root = tmp_path_factory.mktemp('retrofit')
    entry = build_posttraining(retrofit_spec(parent, root, 2, 1), root/'plan')[0]
    cfg = json.loads(Path(entry['config']).read_text())
    return root, cfg, train(cfg, entry['output'], device='cpu', init_checkpoint=entry['parent']['path']), entry


def continuation_spec(retrofit, root, change=lambda run: None):
    """8 more updates on other rows (start 7 shares no row with the retrofit's training or evaluation rows)."""
    _, cfg, _, entry = retrofit
    run = copy.deepcopy(cfg); del run['model'], run['stage']
    run.update(max_steps=8, data=corpus(root/'fresh', 'train', ['mkvt', 'khop']*4, 7))
    run['optimizer']['warmup_steps'] = 2
    run['protocol']['initialization'] = sr.CONTINUATION
    change(run)
    path = Path(entry['output'])/'latest.pt'
    return dict(parents={'retrofit': dict(path=str(path), sha256=file_hash(path), stage='finetune')},
                runs=[dict(name='continue', parent='retrofit', config=run, evaluations=[ev['spec'] for ev in entry['evaluations']])],
                output_root=str(root/'outputs'), nproc_per_node=1, device='cpu')


def planned(retrofit, root, change=lambda run: None):
    entry = build_posttraining(continuation_spec(retrofit, root, change), root/'plan')[0]
    return entry, json.loads(Path(entry['config']).read_text())


def test_both_initializations_are_retrofits_and_only_one_is_a_continuation():
    first, second = (dict(protocol=dict(initialization=i)) for i in (sr.INITIALIZATION, sr.CONTINUATION))
    assert sr.is_retrofit(first) and sr.is_retrofit(second) and sr.is_continuation(second) and not sr.is_continuation(first)
    assert not sr.is_retrofit(dict(protocol={})) and not sr.is_continuation(dict(protocol={}))


def test_model_config_accepts_only_its_own_retrofit_model_as_an_ssa_parent(retrofit):
    model = retrofit[1]['model']
    assert sr.model_config(model, mark(2, 1), 16) == model
    assert sr.model_config(model, mark(2, 1), 64) == dict(model, reader=dict(model['reader'], max_seq_len=64))
    for other in (mark(1, 3), dict(mark(2, 1), scorer=dict(mark(2, 1)['scorer'], dim=16))):
        with pytest.raises(ValueError, match='or this retrofit model'):
            sr.model_config(model, other, 16)
    with pytest.raises(ValueError, match='or this retrofit model'):
        sr.model_config(dict(model, reader=dict(model['reader'], seg_bias=True)), mark(2, 1), 16)


def test_continuation_loads_the_trained_scorer_and_trains_only_it_with_every_update_hard(retrofit, tmp_path):
    _, parent_cfg, parent_ck, _ = retrofit
    entry, cfg = planned(retrofit, tmp_path)
    assert cfg['model'] == parent_cfg['model'] and cfg['protocol'][sr.KEY] == parent_cfg['protocol'][sr.KEY]
    assert validate_run(cfg).soft_end == 0 and entry['parent']['stage'] == 'finetune'
    model = make_model(cfg['model']); sr.load_parent(model, parent_ck, cfg)      # what train() loads before the first update
    assert all(torch.equal(v, parent_ck['model'][k]) for k, v in model.state_dict().items())
    init = entry['parent']['path']
    first = train(cfg, tmp_path/'first', device='cpu', init_checkpoint=init, stop_after=1)
    torch.manual_seed(cfg['seed']); fresh = part(make_model(cfg['model']).state_dict(), 'scorer')
    moved = lambda state, start: max((v - start[k]).abs().max().item() for k, v in part(state, 'scorer').items())
    lr = learning_rate(cfg['optimizer'], 1, 8)                                   # one AdamW update moves a weight by about lr
    assert first['history'][0]['lr'] == lr and 0 < moved(first['model'], parent_ck['model']) < 2*lr < moved(first['model'], fresh)
    out = train(cfg, entry['output'], device='cpu', init_checkpoint=init)
    assert out['step'] == out['hard_steps'] == 8 and [row['phase'] for row in out['history']] == ['hard']*8
    assert [row['lr'] for row in out['history']] == [learning_rate(cfg['optimizer'], s, 8) for s in range(1, 9)]
    assert all(torch.equal(v, parent_ck['model'][k]) for k, v in part(out['model'], 'reader').items())
    assert any(not torch.equal(v, parent_ck['model'][k]) for k, v in part(out['model'], 'scorer').items())
    assert any(row['grad_norm'] > 0 for row in out['history'])
    assert out['provenance']['parameter_count']['trainable'] == sum(v.numel() for v in fresh.values())
    assert (out['provenance']['parent']['sha256'], out['provenance']['parent']['stage']) == (entry['parent']['sha256'], 'finetune')
    train(cfg, tmp_path/'cut', device='cpu', init_checkpoint=init, stop_after=3)
    resumed = train(cfg, tmp_path/'cut', device='cpu', resume=True)
    assert all(torch.equal(v, out['model'][k]) for k, v in resumed['model'].items())


def test_continuation_contract_rejects_other_parents_and_changed_settings(parent, retrofit, tmp_path):
    base, _, transformer = parent
    root, parent_cfg, parent_ck, old = retrofit
    entry, cfg = planned(retrofit, tmp_path)
    init = entry['parent']['path']
    for change in (dict(soft_fraction=.4), dict(stage='pretrain')):
        with pytest.raises(ValueError): validate_run(dict(cfg, **change))
    for n, change in enumerate((lambda c: c.update(seed=8), lambda c: c.update(global_batch_tokens=128),
                                lambda c: c['ssa_training'].update(sample_temp=.5), lambda c: c['optimizer'].update(weight_decay=.1))):
        bad = copy.deepcopy(cfg); change(bad)
        with pytest.raises(ValueError, match='Retrofit continuation requires'):
            train(bad, tmp_path/f'changed-{n}', device='cpu', init_checkpoint=init)
    bad = copy.deepcopy(cfg); bad['protocol'][sr.KEY]['reader_sha256'] = '1'*64     # the marker must be the parent's
    with pytest.raises(ValueError, match='Retrofit continuation requires'):
        train(bad, tmp_path/'bad-hash', device='cpu', init_checkpoint=init)
    with pytest.raises(ValueError, match='differs from its parent'):                # a Transformer is not a retrofit run
        train(cfg, tmp_path/'transformer-parent', device='cpu', init_checkpoint=base/'task/latest.pt')
    with pytest.raises(ValueError, match='differs from its parent'):                # a first retrofit cannot start from one
        train(parent_cfg, tmp_path/'retrofit-of-retrofit', device='cpu', init_checkpoint=init)
    (tmp_path/'other').mkdir()
    with pytest.raises(ValueError, match='or this retrofit model'):                 # the plan refuses another layout
        planned(retrofit, tmp_path/'other', lambda run: run['protocol'][sr.KEY].update(mem_chunks=1, window_chunks=3))
    tampered = copy.deepcopy(parent_ck)                                             # a reader that is not the marker's
    name = next(k for k in tampered['model'] if k.startswith('reader.blocks'))
    tampered['model'][name] = tampered['model'][name] + 1e-3
    with pytest.raises(ValueError, match='Converted reader differs'):
        sr.load_parent(make_model(cfg['model']), tampered, cfg)
    assert sr.reader_sha256(transformer, cfg['protocol'][sr.KEY]) == cfg['protocol'][sr.KEY]['reader_sha256']


def test_task_recovery_metadata_loads_for_both_retrofit_initializations(tmp_path):
    from needle_task.slm.recovery_diagnostics import load_task_names
    (tmp_path/'records.jsonl').write_text(''.join(json.dumps(dict(task=t)) + '\n' for t in ('mkvt', 'khop', 'mkvt')))
    records = dict(path='records.jsonl', bytes=(tmp_path/'records.jsonl').stat().st_size, sha256=file_hash(tmp_path/'records.jsonl'))
    data = SimpleNamespace(root=tmp_path, manifest=dict(records=records, examples=3))
    cfg = lambda i: dict(stage='finetune', family='multitask', model=dict(architecture='ssa'), protocol=dict(
        initialization=i, tasks=['mkvt', 'khop'], task_recovery_diagnostics=True, family_recovery_quota=True))
    assert load_task_names(data, cfg(sr.INITIALIZATION)) == load_task_names(data, cfg(sr.CONTINUATION)) == ['mkvt', 'khop', 'mkvt']
    with pytest.raises(ValueError, match='Task recovery diagnostics require'):
        load_task_names(data, cfg('something_else'))


def test_production_continuation_config_changes_only_what_it_declares():
    """The exact production config, derived from the retrofit pilot's (a placeholder reader hash): hard at both
    ends, warm-up to 1e-4 at update 624, 0 at update 6,240, and the sampling temperature starting again at 1."""
    id = 'posttrain/scorer-retrofit/transformer-2k/m34-w1/continue'
    pilot, cfg = C.chain(C.load(id)['parent'], DATA), C.chain(id, DATA)
    schedule = validate_run(cfg)
    assert (schedule.soft_end, schedule.steps, cfg['soft_fraction'], cfg['max_steps']) == (0, 6240, 0, 6240)
    assert 6240 * (cfg['global_batch_tokens'] // cfg['context']) == 399360 and C.load(id)['readouts'] == [1560, 6240]
    lr = lambda step: learning_rate(cfg['optimizer'], step, 6240)
    assert (lr(1), lr(624), lr(6240)) == (1e-4/624, 1e-4, pytest.approx(0, abs=1e-20)) and lr(1560) == pytest.approx(9.330127e-5, rel=1e-6)
    options = lambda hard: phase_options(cfg, schedule, hard, hard + 1, hard)
    assert all(options(step)['anneal'] is None for step in (0, 1, 1559, 6239))
    assert [options(step)['sample_temp'] for step in (0, 127, 128, 6239)] == [1., 1., .99, .99**48]
    reader = cfg['model']['reader']
    assert (reader['mem_chunks'], reader['window_chunks'], reader['chunk_size'], reader['seg_bias']) == (34, 1, 16, False)
    assert cfg['model'] == pilot['model'] and cfg['ssa_training'] == pilot['ssa_training'] and cfg['protocol'][sr.KEY] == pilot['protocol'][sr.KEY]
    assert cfg['protocol']['family_recovery_quota'] is True and cfg['protocol']['optimizer_initialization'] == 'fresh_scorer_adamw'
    short = copy.deepcopy(cfg); short.update(max_steps=20, checkpoint_every=1, retain_checkpoints=False, wandb=None)
    short['optimizer']['warmup_steps'] = 2
    assert validate_run(short).soft_end == 0                                 # a shortened config of the same recipe
    assert changed(pilot, cfg) == {'max_steps', 'data', 'optimizer.warmup_steps', 'wandb.name', 'protocol.initialization',
                                   'protocol.additional_budget', 'protocol.data_mode', 'protocol.phase_order', 'protocol.readout_updates'}
    assert cfg['data'] == C.resolve(C.load(id)['args']['data'], DATA) and cfg['wandb']['name'] != pilot['wandb']['name']
    for change in (lambda c: c.update(max_steps=6240), lambda c: c.update(seed=101), lambda c: c['optimizer'].update(lr=5e-5),
                   lambda c: c['protocol'].update(initialization=sr.CONTINUATION)):
        bad = copy.deepcopy(pilot); change(bad)
        with pytest.raises(ValueError, match='Expected a finished 1,560-update'): sr.continuation_config(bad, cfg['data'])
