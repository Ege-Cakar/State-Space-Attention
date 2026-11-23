"""The DMS and DCP chains in configs/400m: each stage is the full-attention Transformer's stage with eviction gates
added; DCP's gamma comes from three calibration runs that stop after 390 of the pilot's updates."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'experiments')); sys.path.insert(0, str(ROOT/'tests'))
import config_400m as C  # noqa: E402
from needle_task.slm import data, learned_eviction_stages as learned, posttrain  # noqa: E402
from needle_task.slm.train import validate_run  # noqa: E402

DATA = '/DATA'
STAGES = dict(zip(learned.STAGES, ('pilot', 'refine', 'khop-original', 'khop-fresh', 'khop-extra880')))
ids = lambda method: [f'posttrain/{method}/'+name for name in STAGES.values()]
CALIBRATION = [f'posttrain/dcp-calibration/gamma-{g}' for g in ('0.3', '1', '3')]


@pytest.mark.parametrize('method', ['dms', 'dcp'])
def test_stages_form_the_chain_of_the_2k_transformer(method):
    assert [i for i in C.ids() if i.startswith(f'posttrain/{method}/')] == sorted(ids(method))
    parent = 'pretrain/transformer-2k'
    for (stage, name), id in zip(STAGES.items(), ids(method)):
        c = C.load(id); cfg = C.chain(id, DATA); mark = cfg['protocol'][learned.KEY]
        assert c['parent'] == parent and c['args']['stage'] == mark['stage'] == stage and mark['method'] == method
        assert cfg['max_steps'] == learned.STEPS[stage] and mark['prior_updates'] == learned.PRIOR[stage]
        assert json.loads(mark['reference_config_json']) == C.chain(c['args']['reference'], DATA)
        assert set(C.deps(id)) >= {(parent, 'done'), (c['args']['reference'], 'plan')}
        validate_run(cfg); parent = id
    assert sum(learned.STEPS.values()) == 9560


def test_the_eviction_settings():
    dms, dcp = (C.load(ids(m)[0])['args']['eviction'] for m in ('dms', 'dcp'))
    assert all(C.load(i)['args']['eviction'] == e for m, e in (('dms', dms), ('dcp', dcp)) for i in ids(m))
    assert (8192-dms['window']-1) / dms['final_cr'] + dms['window'] + 1 == pytest.approx(576)  # 257 recent + 319 older
    assert dcp == dict(rank=64, beta_init=2., alpha_max=8., alpha_updates=7800, gamma=1.)  # alpha 1 -> 8 over the 7,800 mixed-task updates


def test_calibration_runs_are_the_dcp_pilot_with_a_compressed_alpha_stopped_after_390_updates():
    pilot = C.chain(ids('dcp')[0], DATA)
    for id, gamma in zip(CALIBRATION, (.3, 1., 3.)):
        c = C.load(id); cfg = C.chain(id, DATA); e = cfg['model']['eviction']
        assert (c['parent'], c['resources']['stop_after'], c['readouts']) == ('pretrain/transformer-2k', 390, [390])
        assert e == dict(pilot['model']['eviction'], alpha_updates=390, gamma=gamma)
        assert dict(cfg, model=None, wandb=None) == dict(pilot, model=None, wandb=None)  # max_steps 1,560: the pilot's schedules
    decision = C.load('diagnostics/dcp-calibration/decision')
    assert decision['checkpoints'] == dict(checkpoint=CALIBRATION) and decision['data']['corpus'] == '@data:refine-allfresh/data/joint-s100'
    assert C.resolve(decision['data']['corpus'], DATA) == C.chain('posttrain/refine/transformer-2k', DATA)['data']  # the mixed-task corpus
    argv = C.plan(decision['id'], data_dir=DATA, output_dir='/O')[0]['argv']
    assert argv.count('--checkpoint') == 3 and {(i, 'done') for i in CALIBRATION} <= set(C.deps(decision['id']))


def test_a_run_that_stops_early_is_complete_at_its_stop(tmp_path, monkeypatch):
    id = CALIBRATION[1]; path = C._checkpoint(id, tmp_path); path.parent.mkdir(parents=True)
    monkeypatch.setattr(C, 'build', lambda *a, **k: None)
    train = C.plan(id, data_dir=DATA, output_dir=tmp_path)
    assert len(train) == 2 and train[1]['argv'][-2:] == ['--stop-after', '390']
    torch.save(dict(step=200, total_steps=1560), path); assert C._unfinished(id, tmp_path) == 'checkpoint at step 200 of 390'
    torch.save(dict(step=390, total_steps=1560), path); assert C._unfinished(id, tmp_path) is None
    assert len(C.plan(id, data_dir=DATA, output_dir=tmp_path)) == 1  # finished: build only, so a rerun cannot train on


@pytest.mark.parametrize('id', [*ids('dms')[:2], ids('dcp')[0], CALIBRATION[0]])
def test_the_plan_declares_the_model_with_gates(id, tmp_path, monkeypatch):
    c = C.load(id); parent = C.chain(c['parent'], DATA); steps = parent['max_steps'] or 28662
    ck = dict(config=parent, model={'reader.w': torch.arange(4.)}, step=steps, total_steps=steps, examples=steps*64, window_rows=0,
              rank_states=[dict(recovery_buffer=[])], hard_steps=steps, provenance=dict(corpus='e'*64))
    path = C._checkpoint(c['parent'], tmp_path/'O'); path.parent.mkdir(parents=True); torch.save(ck, path)
    config = tmp_path/'reference.json'; config.write_text(json.dumps(C.chain(c['args']['reference'], DATA)))
    manifest = tmp_path/'O'/c['args']['reference']/'plan'/'manifest.json'; manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(dict(runs=[dict(config=str(config))])))
    monkeypatch.setattr(data, 'ExampleCorpus', lambda root, verify=False: SimpleNamespace(identity='f'*64))
    built = []
    monkeypatch.setattr(posttrain, 'build_posttraining', lambda spec, destination: built.append(spec) or [])
    C.build(id, data_dir=DATA, output_dir=tmp_path/'O')
    run = built[0]['runs'][0]['config']; cfg = C.chain(id, DATA)
    assert run['model'] == cfg['model'] and run['model']['architecture'] == 'transformer_'+c['args']['method'] and 'stage' not in run
    info = dict(model=parent['model'], stage=parent['stage'] if parent['stage'] == 'pretrain' else 'finetune', context=parent['context'])
    assert posttrain.run_config(run, info) == cfg  # the plan keeps the declared model instead of the parent's


@pytest.mark.parametrize('method', ['dms', 'dcp'])
def test_the_endpoint_evaluation_uses_the_capped_decoder_and_scores_k_hop_per_hop(method, tmp_path, monkeypatch):
    c = C.load(f'eval/{method}/khop-extra880/880'); base = C.load('eval/khop/transformer-2k/extra880/880')
    assert (c['train'], c['kv_eviction'], c['indices'], c['sidecars']) == (ids(method)[-1], 'learned_cap576', base['indices'], base['sidecars'])
    monkeypatch.setattr(C, '_null_id', lambda tokenizer: 7)
    steps = C.plan(c['id'], data_dir=DATA, output_dir=tmp_path, tokenizer='TOK')
    assert len(steps) == 55 and steps[0]['argv'][-2:] == ['--null-id', '7'] and '--null-id' not in steps[1]['argv']
    assert [r[2] for r in C._eval_results(c, tmp_path)][:2] == [tmp_path/c['id']/'evaluation-000-per-hop.json', None]
    probe = C.load(f'diagnostics/distinct-positions/{method}'); argv = C.plan(probe['id'], data_dir=DATA, output_dir=tmp_path)[0]['argv']
    assert argv.count('--mkvt') == 6 and argv.count('--ruler') == 13 and C.deps(probe['id'])[-1] == (ids(method)[-1], 'done')
    assert all(e['context_limit'] == 8192 for e in C._suite('extra59') if e.get('data') in probe['data']['mkvt']+probe['data']['ruler'])


@pytest.mark.parametrize('method', ['dcp', 'dms'])
def test_distinct_positions_agree_with_the_decoders_own_counts(method):
    from test_kv_learned_eviction import model
    from experiments.diagnostics.distinct_positions import counts, memberships
    from needle_task.slm.kv_learned_eviction import LearnedEvictionDecoder
    m = model(method, **({'window': 2} if method == 'dms' else {})); ids_ = torch.randint(0, 32, (1, 45), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        d = LearnedEvictionDecoder(m, cap=12, block=4); d.run(ids_)
    (rule, kept), stats = memberships(d), d.stats()
    assert counts(rule)['per_head_mean'] == pytest.approx(stats['rule_mean']) and counts(rule)['per_head_max'] == stats['rule_max']
    assert counts(kept)['per_head_mean'] == pytest.approx(stats['kept_mean']) and counts(kept)['per_head_max'] == stats['kept_max']
    assert stats['kept_max'] <= counts(kept)['per_layer_union_max'] <= counts(kept)['model_union'] <= 45


def test_calibration_measures_kept_tokens_and_decides_by_the_rule(tmp_path, monkeypatch):
    from test_kv_learned_eviction import model
    from experiments.diagnostics import dcp_calibration as cal
    from needle_task.slm.data import write_examples
    tokens = [i % 31 + 1 for i in range(40)]; rows = [dict(input_ids=tokens, labels=[-100]+tokens[1:])]*3
    write_examples(tmp_path/'corpus', rows, vocab_size=32, provenance={})
    monkeypatch.setattr(cal, 'MIN_LENGTH', 40); monkeypatch.setattr(cal, 'TARGET', 20); monkeypatch.setattr(cal, 'PARITY_LENGTH', 40)
    monkeypatch.setattr(torch, 'autocast', lambda *a, **k: torch.no_grad())  # CPU: the BF16 pass runs in FP32 here
    paths = []
    for gamma in (.3, 1., 3.):
        m = model('dcp', gamma=gamma); ck = tmp_path/f'gamma{gamma:g}.pt'; paths.append(str(ck))
        torch.save(dict(config=dict(model=dict(architecture=m.architecture, reader=json.loads(json.dumps(m.reader.cfg.__dict__)),
                                               eviction=m.reader.eviction)), model=m.state_dict(), step=390), ck)
    with __import__('contextlib').suppress(SystemExit):  # the tiny models may keep no gamma within a factor of 2
        cal.main([x for p in paths for x in ('--checkpoint', p)] + ['--corpus', str(tmp_path/'corpus'), '--output', str(tmp_path/'O'), '--device', 'cpu'])
    out = json.loads((tmp_path/'O'/'result.json').read_text())
    assert [r['gamma'] for r in out['runs']] == [.3, 1., 3.] and all(r['parity_float32']['argmax_agreement'] == 1. for r in out['runs'])
    assert all(0 < r['bfloat16']['kept_mean'] <= 40 for r in out['runs'])
    best = min(out['runs'], key=lambda r: abs(__import__('math').log(r['bfloat16']['kept_mean']/20)))
    assert out['decision']['gamma'] in (best['gamma'], None) and set(out['decision']['candidates']) == {'0.3', '1.0', '3.0'}
