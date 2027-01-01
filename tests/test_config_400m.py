"""configs/400m: every config derives to its recorded snapshot, and the runner plans complete commands."""
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
import config_400m as C  # noqa: E402

DATA = '/DATA'  # derivation only builds paths; nothing is read from here
TRAIN = [i for i in C.ids() if C.load(i)['kind'] in ('pretrain', 'posttrain', 'hf_train')]


def test_inventory():
    kinds = [C.load(i)['kind'] for i in C.ids()]
    assert {k: kinds.count(k) for k in set(kinds)} == dict(data=18, pretrain=8, posttrain=81, eval=78, diagnostic=28, hf_train=4, hf_eval=9)


@pytest.mark.parametrize('id', TRAIN)
def test_derived_config_equals_its_recorded_snapshot(id):
    from needle_task.slm.train import validate_run
    c, derived = C.load(id), C.chain(id, DATA)
    assert C.mask(derived, DATA) == c['expect']
    assert C.digest(C.comparable(c['expect'], id)) == c['recorded_digest']  # the recorded run config, paths and pins masked
    validate_run(derived)


def test_recovery_snapshot_fill_scrub_and_study_label():
    from experiments.token_train import parse_args
    from needle_task.slm.study_treatment import label
    defaults = vars(parse_args([]))
    recovery = C.load('pretrain/ssa-recovery-on')['config']['ssa_training']['recovery']
    policy = json.loads((C.CONFIGS/'inputs/ssa_task_recovery.policy.json').read_text())['recovery']
    assert set(recovery) == set(defaults) and C.FILLED['pretrain/ssa-recovery-on'] == ('attention_control', 'kv_dtype', 'stage_gate_source')
    assert {k: recovery[k] for k in C.FILLED['pretrain/ssa-recovery-on']} == {k: defaults[k] for k in C.FILLED['pretrain/ssa-recovery-on']} \
        == {k: policy[k] for k in C.FILLED['pretrain/ssa-recovery-on']} == dict(attention_control='standard', kv_dtype='float32', stage_gate_source='legacy')
    masked = C.comparable(C.load('pretrain/ssa-recovery-on')['expect'], 'pretrain/ssa-recovery-on')
    assert len(masked['ssa_training']['recovery']) == 200
    assert {k: masked['ssa_training']['recovery'][k] for k in C.SCRUBBED} == dict.fromkeys(C.SCRUBBED, '<scrubbed>')
    def snapshots(v):  # every recovery snapshot, embedded configs included
        if isinstance(v, list): return [s for x in v for s in snapshots(x)]
        if not isinstance(v, dict): return []
        return ([v['recovery']] if isinstance(v.get('recovery'), dict) else []) + [s for x in v.values() for s in snapshots(x)]
    found = [r for i in TRAIN for r in snapshots(C.load(i)['expect'])] + [policy]
    assert len(found) > 13 and all({k: r[k] for k in C.SCRUBBED} == {k: defaults[k] for k in C.SCRUBBED}
                                   == dict(wandb_project='ssa', wandb_name=None, save_dir=None, text_path='') for r in found)
    assert label('control') == 'ssa-control' == C.load('posttrain/refine/ssa')['expect']['protocol']['recipe']
    assert C.comparable(C.load('posttrain/refine/ssa')['expect'], 'posttrain/refine/ssa')['protocol']['recipe'] == '<study-label>'
    higher = C.comparable(C.load('posttrain/khop/ssa-trainable/original')['expect'], 'x')['protocol']
    assert higher['study_treatment'] == 'control' and higher['recipe'] == 'khop-n256-h4-8-16-20261009-v1'  # other recipes stay compared


def test_graph_and_evaluations_are_consistent():
    configs = {i: C.load(i) for i in C.ids()}
    for i, c in configs.items():
        assert i == c['id']
        if c['kind'] == 'posttrain':
            assert configs[c['parent']]['kind'] in ('pretrain', 'posttrain')
            assert all(s % c['resources']['retain_every'] == 0 for s in c['readouts'])
            assert c['readouts'][-1] == c['resources'].get('stop_after', c['expect']['max_steps'])
        if c['kind'] == 'eval' and 'indices' in c:
            t = configs[c['train']]; suite = json.loads((C.CONFIGS/'suites'/f'{t["evaluations"]}.json').read_text())
            assert c['indices'] and max(c['indices']) < len(suite)
            assert c['step'] in ('final', 'parent') or c['step'] in t['readouts'][:-1]
            assert all(suite[int(k)]['metric'] == 'khop_whole_sequence_exact' for k in c.get('sidecars', {}))
        if c['kind'] == 'data':
            assert all(configs[r]['kind'] == 'data' for r in c.get('requires', []))


def test_configs_hold_no_paths_or_logging_destinations():
    def walk(value, key=None):
        if isinstance(value, dict): return [s for k, v in value.items() for s in walk(v, k)]
        if isinstance(value, list): return [s for v in value for s in walk(v, key)]
        return [(key, value)]
    for path in C.CONFIGS.rglob('*.json'):
        leaves = walk(json.loads(path.read_text()))
        assert not [v for _, v in leaves if isinstance(v, str) and v.startswith('/')], path
        assert not [v for k, v in leaves if k in ('project', 'entity') and v is not None], path


def _plan(id, tmp_path, **kwargs):
    return C.plan(id, data_dir=tmp_path/'D', output_dir=tmp_path/'O', **kwargs)


def test_data_plans(tmp_path):
    D = (tmp_path/'D').resolve()
    steps = _plan('data/posttrain-v1', tmp_path, ruler_root='/ruler', tokenizer='/tok')
    assert steps[0]['argv'][1:] == [str(ROOT/'experiments/slm/posttrain_v1/fetch_assets.py'), str(D/'posttrain-v1/assets'), '/ruler']
    assert json.loads(steps[0]['writes'][str(D/'posttrain-v1/recipe.json')])['id'] == '400m-posttrain-v1-20260921'
    assert steps[1]['argv'][1:4] == ['-m', 'needle_task.slm.posttrain_data', '--recipe'] and str(D/'tinystories/TinyStories-train.txt') in steps[1]['argv']
    assert len(_plan('data/refine-allfresh', tmp_path, ruler_root='/ruler', tokenizer='/tok')) == 59
    argv = _plan('data/khop-n256', tmp_path, tokenizer='/tok')[0]['argv']
    assert argv[1:5] == ['-m', 'needle_task.slm.khop_data', 'n256', '--output'] and argv.count('--input') == 5
    assert str(D/'refine-allfresh/data/cells/khop-n256/prepared') in argv and str(D/'khop-atomic/data/joint-s100') in argv
    assert argv[argv.index('--excluded')+1] == '38196'
    argv = _plan('data/khop-bpe24960', tmp_path)[0]['argv']
    assert argv.count('--prior') == 16 and argv[argv.index('--prior')+1:argv.index('--prior')+3] == ['pilot_train', str(D/'posttrain-v1/data/prepared/khop-n100/train')]
    argv = _plan('data/khop-atomic', tmp_path, tokenizer='/tok')[0]['argv']
    assert argv[argv.index('--joint')+1] == str(D/'khop-bpe24960/data/joint-s100') and argv.count('--input') == 4
    assert _plan('data/khop-monitor', tmp_path)[0]['argv'].count('--monitor') == 54
    assert _plan('data/tinystories', tmp_path)[0]['argv'][2] == 'check-file'
    with pytest.raises(ValueError, match='--tokenizer'):
        _plan('data/khop-fresh', tmp_path)


def test_pretrain_plan(tmp_path, capsys):
    (step,) = _plan('pretrain/ssa', tmp_path)
    O = (tmp_path/'O').resolve()
    assert step['argv'][1:] == ['-m', 'needle_task.slm.launch', 'supervise', '--config', str(O/'pretrain/ssa/config.json'),
                                '--output', str(O/'pretrain/ssa/run'), '--nproc-per-node', '4']
    cfg = json.loads(step['writes'][str(O/'pretrain/ssa/config.json')])
    assert cfg['data'] == str((tmp_path/'D/slimpajama-15b').resolve()) and cfg['wandb']['mode'] == 'offline'
    assert C.mask(cfg, tmp_path/'D') == C.load('pretrain/ssa')['expect'] and step['env']['WANDB_MODE'] == 'offline'
    (step,) = _plan('pretrain/ssa', tmp_path, gpus=2, micro_batch=2)
    assert 'WARNING' in capsys.readouterr().err and '--nproc-per-node' in step['argv'] and step['argv'][-1] == '2'
    assert json.loads(next(iter(step['writes'].values())))['micro_batch_size'] == 2


def test_posttrain_plan(tmp_path):
    build, run = _plan('posttrain/refine/ssa', tmp_path)
    O = (tmp_path/'O').resolve()
    assert build['argv'][1:4] == [str(ROOT/'experiments/config_400m.py'), 'build', 'posttrain/refine/ssa']
    assert run['argv'][1:5] == ['-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=4']
    assert run['argv'][6:] == ['needle_task.slm.posttrain', 'run', '--manifest', str(O/'posttrain/refine/ssa/plan/manifest.json'),
                               '--name', 'refine-ssa', '--retain-every', '1560']


def test_evaluation_plans(tmp_path, monkeypatch):
    O = (tmp_path/'O').resolve(); runs = O/'posttrain/refine/ssa/runs/refine-ssa'
    steps = _plan('eval/refine/ssa/1560', tmp_path)
    assert len(steps) == 58 and steps[3]['argv'][1:] == ['-m', 'needle_task.slm.posttrain', 'evaluate', '--manifest',
        str(O/'posttrain/refine/ssa/plan/manifest.json'), '--name', 'refine-ssa', '--index', '3',
        '--output', str(runs/'evaluation-003-step00001560.json'), '--step', '1560']
    assert _plan('eval/pilot/ssa/parent', tmp_path)[0]['argv'][-1] == 'parent'
    from types import SimpleNamespace
    from test_khop_data import BPE
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: BPE())))
    (step,) = _plan('eval/khop/transformer-576/extra880/440', tmp_path, tokenizer='/tok')
    assert step['argv'][-6:] == ['--wrapper', 'evaluate_with_hops', '--sidecar', str(O/'posttrain/khop/transformer-576/extra880/runs/'
        'khop-transformer-576-extra880/evaluation-000-step00000440-per-hop.json'), '--null-id', str(100+ord('~'))]
    check, *loss = _plan('eval/pretrain/ssa-recovery-on/final', tmp_path)
    assert check['argv'][2] == 'check-checkpoint' and [s['argv'][s['argv'].index('--context')+1] for s in loss] == ['2048', '8192']


def test_posttrain_evaluate_scores_parent_intermediate_and_final(tmp_path):
    from needle_task.slm.posttrain import evaluation_argv, evaluation_output
    config = tmp_path/'run.json'; config.write_text(json.dumps(dict(max_steps=880)))
    run = tmp_path/'runs/x'; planned = run/'evaluation-000.json'
    entry = dict(config=str(config), config_identity='c'*64, output=str(run), training_data=dict(identity='t'*64),
                 parent=dict(path=str(tmp_path/'parent.pt'), sha256='p'*64, config_identity='q'*64, step=440),
                 evaluations=[dict(identity='d'*64, output=str(planned), argv=['task', '--checkpoint', str(run/'latest.pt'),
                                   '--device', 'cuda', '--output', str(planned)])])
    final = evaluation_argv(entry, 0, planned)
    assert final[2] == str(run/'latest.pt') and final[final.index('--expected-step')+1] == '880'
    assert final[final.index('--generation-strategy')+1] == 'full_prefix_recompute'
    parent = evaluation_argv(entry, 0, evaluation_output(entry, 0, 'parent'), 'parent')
    assert parent[2] == str(tmp_path/'parent.pt') and parent[parent.index('--expected-config-identity')+1] == 'q'*64
    assert '--expected-parent-sha256' not in parent and parent[parent.index('--expected-step')+1] == '440'
    middle = evaluation_argv(entry, 0, run/'evaluation-000-step00000440.json', 440)
    assert middle[2] == str(run/'step-00000440.pt') and middle[middle.index('--output')+1].endswith('-step00000440.json')
    with pytest.raises(ValueError, match='output'):
        evaluation_argv(entry, 0, planned, 440)
    with pytest.raises(ValueError, match='step'):
        evaluation_argv(entry, 0, run/'evaluation-000-step00000881.json', 881)


def test_launch_runs_outside_slurm_without_requeue(tmp_path, monkeypatch):
    from needle_task.slm import launch
    for key in [k for k in os.environ if k.startswith('SLURM_')]: monkeypatch.delenv(key)
    commands = []
    monkeypatch.setattr(launch, 'supervise', lambda command, *a, **k: commands.append(command) or 1)
    monkeypatch.setattr(launch.subprocess, 'run', lambda *a, **k: pytest.fail('requeued outside Slurm'))
    monkeypatch.setattr(sys, 'argv', ['launch', 'supervise', '--config', str(tmp_path/'c.json'), '--output', str(tmp_path/'run'),
                                     '--nproc-per-node', '2'])
    with pytest.raises(SystemExit) as status:
        launch.main()
    assert status.value.code == 1 and '--nproc-per-node=2' in commands[0]
    assert json.loads((tmp_path/'operations/run/last_exit.json').read_text())['job_id'] is None
    monkeypatch.setattr(sys, 'argv', sys.argv[:-2])
    with pytest.raises(ValueError, match='nproc-per-node'):
        launch.main()


def test_recorded_identity_pins_are_provenance_only():
    from needle_task.slm import lr_history_match, study_treatment
    cfg = C.chain('posttrain/refine/transformer-2k', DATA)
    cfg['protocol']['lr_history_match']['source_identity'] = 'f'*64  # another library's identity
    lr_history_match.validate_config(cfg)
    assert not hasattr(study_treatment, 'PARENT_SHA')
    assert not re.search(r'pinned_source_ok|SSA_ACCEPT_SOURCE_PIN', (ROOT/'needle_task/slm/baseline_lr_ablation.py').read_text())


@pytest.mark.parametrize('id', ['posttrain/pilot/ssa', 'posttrain/refine/ssa', 'posttrain/khop/transformer-576/extra880',
                                'posttrain/khop/ssa-frozen/original'])
def test_build_derives_from_the_parent_checkpoint(id, tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace
    from needle_task.slm import data, posttrain
    c = C.load(id); parent = C.chain(c['parent'], DATA)
    scales = parent['protocol'].get('refinement', dict(reader_lr_scale=1., scorer_lr_scale=1.))
    roles = ('reader', 'scorer') if parent['model']['architecture'] == 'ssa' else ('reader',)
    steps = parent['max_steps'] or 28662
    ck = dict(config=parent, model={'reader.w': torch.arange(4.)}, step=steps, total_steps=steps, examples=steps*64, window_rows=0,
              rank_states=[dict(recovery_buffer=[])], hard_steps=steps, provenance=dict(corpus='e'*64),
              optimizer=dict(param_groups=[dict(group_name=f'{r}_{k}', lr_scale=scales[f'{r}_lr_scale']) for r in roles for k in ('decay', 'no_decay')]))
    path = C._checkpoint(c['parent'], tmp_path/'O'); path.parent.mkdir(parents=True); torch.save(ck, path)
    if 'reference' in c.get('args', {}):
        config = tmp_path/'reference.json'; config.write_text(json.dumps(C.chain(c['args']['reference'], DATA)))
        manifest = tmp_path/'O'/c['args']['reference']/'plan'/'manifest.json'; manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(dict(runs=[dict(config=str(config))])))
    monkeypatch.setattr(data, 'ExampleCorpus', lambda root, verify=False: SimpleNamespace(identity='f'*64))
    built = []
    monkeypatch.setattr(posttrain, 'build_posttraining', lambda spec, destination: built.append((spec, destination)) or [])
    C.build(id, data_dir=DATA, output_dir=tmp_path/'O')
    (spec, destination), = built
    run = spec['runs'][0]
    assert destination == (tmp_path/'O'/id/'plan').resolve() and run['name'] == C.run_name(id) and len(run['evaluations']) == int(c['evaluations'][-2:])
    assert spec['parents']['parent']['stage'] == ('pretrain' if id.startswith('posttrain/pilot/') else 'finetune')
    assert spec['nproc_per_node'] == c['resources']['nproc_per_node'] and run['config']['micro_batch_size'] == c['resources']['micro_batch_size']
    if parent['stage'] == 'finetune':
        from needle_task.slm.staged_refinement import reader_hash_from_checkpoint
        assert run['config']['protocol']['reader_sha256'] == reader_hash_from_checkpoint(ck)


def test_removed_pointer_fields_and_recorded_digests():
    from needle_task.slm.train import validate_run
    for id in [i for i in TRAIN if i.startswith('pretrain/')]:
        c = C.load(id)
        assert not set(C.DROPPED) & set(c['config']['protocol']) and not set(C.DROPPED) & set(c['expect']['protocol'])
        validate_run(C.chain(id, DATA))
    recipe = json.loads((C.CONFIGS/'inputs/posttrain_v1_recipe.json').read_text())
    assert 'decision_record' not in recipe and not any('ssa_policy' in p for p in recipe['parents'].values())
    for id in [i for i in C.ids() if i.startswith('data/')]:
        digests = C.load(id).get('content_digests', {})
        assert bool(digests) == (id != 'data/tinystories')
        assert all(k.split('/')[0] == id.split('/')[1] and re.fullmatch('[0-9a-f]{64}', v) for k, v in digests.items())
    assert sum(len(C.load(i).get('content_digests', {})) for i in C.ids() if i.startswith('data/')) == 224  # 196 + 28 Qwen corpora


def test_data_steps_end_with_verification(tmp_path):
    D = str((tmp_path/'D').resolve())
    *_, check = _plan('data/khop-n256', tmp_path, tokenizer='/tok')
    assert check['argv'][1:] == [str(ROOT/'experiments/config_400m.py'), 'verify-data', 'data/khop-n256', '--data-dir', D]
    assert _plan('data/khop-n256', tmp_path, tokenizer='/tok', accept_data_mismatch=True)[-1]['argv'][-1] == '--accept-data-mismatch'
    assert 'verify-data' not in _plan('data/tinystories', tmp_path)[-1]['argv']


def test_verify_data_reports_differing_and_missing_corpora(tmp_path, monkeypatch, capsys):
    from needle_task.slm.corpus_digest import content_digest
    from needle_task.slm.data import write_corpus
    for name, tokens in (('same', [3, 4, 5]), ('other', [3, 4, 6])):
        write_corpus(tmp_path/'fx'/name, [tokens], vocab_size=32, provenance=dict(split='test'))
    good = content_digest(tmp_path/'fx/same')
    fake = dict(id='data/fx', kind='data', content_digests={'fx/same': good, 'fx/other': good, 'fx/missing': good})
    configs = dict(C._configs(), **{'data/fx': fake})
    monkeypatch.setattr(C, '_configs', lambda: configs)
    assert [corpus for corpus, _ in C.data_mismatches(fake, tmp_path)] == ['fx/other', 'fx/missing']
    verify = lambda *flags: C.main(['verify-data', 'data/fx', '--data-dir', str(tmp_path), *flags])
    for flags in ((), ('--accept-data-mismatch',)):  # a missing corpus fails even when differences are accepted
        with pytest.raises(SystemExit, match='1 corpora missing or unreadable'):
            verify(*flags)
        err = capsys.readouterr().err
        assert 'fx/other: content digest' in err and 'fx/missing: unreadable' in err
    configs['data/fx'] = dict(fake, content_digests={'fx/same': good, 'fx/other': good})
    with pytest.raises(SystemExit, match=re.escape('1 corpora differ from the recorded data (pass --accept-data-mismatch')):
        verify()
    verify('--accept-data-mismatch')
    assert '1 of 2 corpora equal the recorded content' in capsys.readouterr().out
    configs['data/fx'] = dict(fake, content_digests={'fx/same': good})
    verify()


# ---- run-chain ----

def _topological(nodes):
    position = {id: i for i, (id, _) in enumerate(nodes)}
    return len(position) == len(nodes) and all(position[d] < position[id] for id, _ in nodes for d, _ in C.deps(id))


def test_dependencies_come_from_the_configs():
    deps = dict(C.deps('posttrain/khop/ssa-frozen/fresh'))
    assert deps.pop('posttrain/khop/ssa-frozen/original') == 'done' and deps.pop('posttrain/khop/ssa-trainable/fresh') == 'plan'
    assert deps == dict.fromkeys(['data/khop-fresh', 'data/khop-n256', 'data/refine-allfresh',  # expect, then suite extra59
                                  'data/posttrain-v1', 'data/khop-atomic', 'data/language-test'], 'done')
    assert dict(C.deps('data/khop-extra880')) == dict.fromkeys(['data/khop-fresh', 'data/khop-n256', 'data/khop-atomic'], 'done')
    assert C.deps('eval/refine/ssa/1560') == [('posttrain/refine/ssa', 'done')]
    assert C.deps('eval/pilot/ssa/parent') == [('posttrain/pilot/ssa', 'plan')]  # the stage's manifest and the parent's checkpoint
    assert C.deps('eval/pretrain/ssa-recovery-on/final') == [('data/language-test', 'done'), ('pretrain/ssa-recovery-on', 'done')]


def test_chain_of_a_frozen_extra880_evaluation():
    target = 'eval/khop/ssa-frozen/extra880/880'
    nodes = C.order([target]); need = dict(nodes)
    assert _topological(nodes) and nodes[-1] == (target, 'done')
    trained = ['pretrain/ssa', 'posttrain/pilot/ssa', 'posttrain/refine/ssa', 'posttrain/khop/ssa-trainable/original',
               *[f'posttrain/khop/ssa-frozen/{s}' for s in ('original', 'fresh', 'extra880')]]
    assert {i for i in need if not i.startswith('data/')} == {*trained, 'posttrain/khop/ssa-trainable/fresh', target}
    assert need['posttrain/khop/ssa-trainable/fresh'] == 'plan' and {need[i] for i in trained} == {'done'}
    assert {i for i in need if i.startswith('data/')} == {i for i in C.ids() if i.startswith('data/') and not any(
        s in i for s in ('haystack', 'qwen-ruler'))}-{'data/khop-monitor'}


def test_chain_of_a_pilot_and_of_all():
    nodes = C.order(['posttrain/pilot/ssa'])
    assert _topological(nodes) and nodes[-1][0] == 'posttrain/pilot/ssa' and {k for _, k in nodes} == {'done'}
    assert {i for i, _ in nodes} == {'data/tinystories', 'data/posttrain-v1', 'data/slimpajama-15b', 'data/language-test',
                                     'pretrain/ssa', 'posttrain/pilot/ssa'}
    every = C.order(C.ids())
    assert _topological(every) and sorted(i for i, _ in every) == sorted(C.ids()) and {k for _, k in every} == {'done'}


def test_chain_rejects_cycles_and_unknown_configs(monkeypatch):
    original = C._configs(); configs = dict(original); monkeypatch.setattr(C, '_configs', lambda: configs)
    with pytest.raises(ValueError, match='Unknown config nope'):
        C.order(['nope'])
    configs['data/tinystories'] = dict(configs['data/tinystories'], requires=['data/refine-allfresh'])
    with pytest.raises(ValueError, match='Dependency cycle: data/posttrain-v1 -> data/tinystories -> data/refine-allfresh -> data/posttrain-v1'):
        C.order(['posttrain/pilot/ssa'])
    configs['data/tinystories'] = original['data/tinystories']
    configs['posttrain/pilot/ssa'] = dict(configs['posttrain/pilot/ssa'], parent='pretrain/missing')
    with pytest.raises(ValueError, match='posttrain/pilot/ssa depends on unknown config pretrain/missing'):
        C.order(['eval/pilot/ssa/1560'])


def test_completion_reads_the_products(tmp_path, monkeypatch):
    import torch
    from needle_task.slm.corpus_digest import content_digest
    from needle_task.slm.data import file_hash, write_corpus
    D, O = (tmp_path/'D').resolve(), (tmp_path/'O').resolve()
    status = lambda id, need='done', **k: C.status(id, need, data_dir=D, output_dir=O, **k)
    configs = dict(C._configs()); monkeypatch.setattr(C, '_configs', lambda: configs)
    for name, tokens in (('same', [3, 4, 5]), ('other', [3, 4, 6])):
        write_corpus(D/'fx'/name, [tokens], vocab_size=32, provenance=dict(split='test'))
    good = content_digest(D/'fx/same')
    configs['data/fx'] = dict(id='data/fx', kind='data', content_digests={'fx/same': good})
    assert status('data/fx') == (True, '')
    configs['data/fx']['content_digests']['fx/missing'] = good
    assert status('data/fx') == status('data/fx', accept=True) == (False, '1 of 2 corpora missing or unreadable')
    configs['data/fx']['content_digests'] = {'fx/same': good, 'fx/other': good}
    with pytest.raises(SystemExit, match='fx/other differ'):
        status('data/fx')
    assert status('data/fx', accept=True) == (True, '1 differing corpora accepted')
    (D/'tinystories').mkdir(); (D/'tinystories/TinyStories-train.txt').write_text('story')
    assert not status('data/tinystories')[0]
    configs['data/tinystories'] = dict(configs['data/tinystories'], sha256=file_hash(D/'tinystories/TinyStories-train.txt'), bytes=5)
    assert status('data/tinystories') == (True, '')
    ck = O/'pretrain/ssa/run/latest.pt'; ck.parent.mkdir(parents=True)
    assert status('pretrain/ssa') == (False, 'no checkpoint')
    for step, done in ((2, False), (3, True)):
        torch.save(dict(step=step, total_steps=3, tokens=7, config=dict(total_tokens=7)), ck)
        assert status('pretrain/ssa') == (done, '' if done else 'checkpoint at step 2 of 3')
    stage = 'posttrain/khop/ssa-frozen/extra880'; manifest = O/stage/'plan/manifest.json'
    assert status(stage, 'plan') == (False, 'plan only') and status(stage) == (False, 'no checkpoint')
    runs = O/stage/'runs/khop-ssa-frozen-extra880'; config = O/stage/'plan/run.json'; planned = runs/'evaluation-000.json'
    entry = dict(name='khop-ssa-frozen-extra880', config=str(config), config_identity='c'*64, output=str(runs),
                 training_data=dict(identity='t'*64), parent=dict(path=str(O/'parent.pt'), sha256='p'*64, config_identity='q'*64, step=1),
                 evaluations=[dict(identity='d'*64, output=str(planned), argv=['task', '--checkpoint', str(runs/'latest.pt'),
                                   '--device', 'cuda', '--output', str(planned)])])
    manifest.parent.mkdir(parents=True); manifest.write_text(json.dumps(dict(runs=[entry]))); config.write_text(json.dumps(dict(max_steps=880)))
    assert status(stage, 'plan') == (True, 'plan only: built')
    readout = 'eval/khop/ssa-frozen/extra880/440'; result = runs/'evaluation-000-step00000440.json'
    assert status(readout) == (False, '1 of 1 results to write')
    runs.mkdir(parents=True); result.write_text(json.dumps(dict(checkpoint=dict(path=str(runs/'step-00000440.pt'), step=440))))
    with pytest.raises(SystemExit, match='per-hop.json is missing or scores another result'):
        status(readout)
    result.with_name(result.stem+'-per-hop.json').write_text(json.dumps(dict(official_result_sha256=file_hash(result))))
    assert status(readout) == (True, '') and _plan(readout, tmp_path) == []
    result.write_text(json.dumps(dict(checkpoint=dict(path=str(runs/'latest.pt'), step=880))))
    with pytest.raises(SystemExit, match='records checkpoint'):
        status(readout)


def test_run_chain_runs_only_incomplete_configs(tmp_path, monkeypatch, capsys):
    import torch
    from needle_task.slm.corpus_digest import content_digest
    from needle_task.slm.data import file_hash, write_corpus
    D, O = (tmp_path/'D').resolve(), (tmp_path/'O').resolve()
    configs = dict(C._configs()); monkeypatch.setattr(C, '_configs', lambda: configs)
    for name in ('slimpajama-15b', 'posttrain-v1', 'language-test'):  # stand-in products: one small corpus each
        write_corpus(D/name, [[3, 4, 5]], vocab_size=32, provenance=dict(split='test'))
        configs['data/'+name] = dict(configs['data/'+name], content_digests={name: content_digest(D/name)})
    (D/'tinystories').mkdir(); (D/'tinystories/TinyStories-train.txt').write_text('story')
    configs['data/tinystories'] = dict(configs['data/tinystories'], sha256=file_hash(D/'tinystories/TinyStories-train.txt'), bytes=5)
    target, train = 'eval/pretrain/ssa-recovery-on/final', 'pretrain/ssa-recovery-on'
    def chain(*flags):
        C.main(['run-chain', target, '--data-dir', str(D), '--output-dir', str(O), *flags])
        return capsys.readouterr().out.splitlines()
    lines = chain('--dry-run')
    assert lines[:7] == [f'{target}: 6 configs in dependency order, 2 to run', '  complete  data/slimpajama-15b',
                         '  complete  data/tinystories', '  complete  data/posttrain-v1', '  complete  data/language-test',
                         f'  to run    {train}  (no checkpoint)', f'  to run    {target}  (2 of 2 results to write)']
    assert [l for l in lines if l.startswith('== ')] == [f'== {train}', f'== {target}'] and len(lines) == 7+2+1+3
    assert ' needle_task.slm.launch supervise ' in lines[8] and not O.exists()  # a dry run writes nothing
    ck = O/train/'run/latest.pt'; ck.parent.mkdir(parents=True); total = C.load(train)['config']['total_tokens']
    torch.save(dict(step=9, total_steps=9, tokens=total, config=dict(total_tokens=total)), ck)
    results = [O/target/f'evaluation-{i:03d}.json' for i in range(2)]; results[0].parent.mkdir(parents=True)
    results[0].write_text(json.dumps(dict(checkpoint=dict(path=str(ck), tokens=total))))
    lines = chain('--dry-run')
    assert lines[0] == f'{target}: 6 configs in dependency order, 1 to run' and f'  complete  {train}' in lines
    commands = [l for l in lines if l.startswith('$ ')]
    assert len(commands) == 2 and ' check-checkpoint ' in commands[0] and commands[1].endswith(f'--output {results[1]}')
    results[1].write_text(results[0].read_text())
    assert chain()[0] == f'{target}: 6 configs in dependency order, 0 to run'  # complete: nothing runs


def test_run_chain_builds_only_the_plan_of_a_reference(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from test_khop_data import BPE
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: BPE())))
    target = 'eval/khop/ssa-frozen/extra880/880'
    C.main(['run-chain', target, '--data-dir', str(tmp_path/'D'), '--output-dir', str(tmp_path/'O'), '--dry-run',
            '--tokenizer', '/tok', '--ruler-root', '/ruler', '--gpus', '1'])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f'{target}: 19 configs in dependency order, 19 to run'
    assert '  to run    posttrain/khop/ssa-trainable/fresh  (plan only)' in lines
    i = lines.index('== posttrain/khop/ssa-trainable/fresh (plan only)')
    assert ' build posttrain/khop/ssa-trainable/fresh ' in lines[i+1] and lines[i+2].startswith('== ')
    torchrun = [l for l in lines if ' torch.distributed.run ' in l]
    assert len(torchrun) == 6 and all('--nproc-per-node=1' in l for l in torchrun)  # --gpus reaches every stage
    assert [l for l in lines if ' --wrapper ' in l][0].endswith('--null-id '+str(100+ord('~')))
    assert not (tmp_path/'O').exists() and not (tmp_path/'D').exists()  # a dry run writes nothing


# ---- stopping a run ----

FAKE_STEP = '''import os, signal, sys, time
from pathlib import Path
out, seen, stop = Path(sys.argv[1]), [], os.environ.get('SSA_STOP_FILE')
for number in (signal.SIGUSR1, signal.SIGTERM): signal.signal(number, lambda n, _: seen.append(signal.Signals(n).name))
(out/'ready').touch()
while not seen and not (stop and Path(stop).exists()): time.sleep(0.05)
time.sleep(0.5)  # a second delivery would land here
(out/'seen').write_text(' '.join(seen)+(' file' if stop and Path(stop).exists() else ''))
raise SystemExit(75)
'''
DRIVER = '''import json, sys
sys.path.insert(0, sys.argv[1]); import config_400m as C
C.execute([(None, json.loads(sys.argv[2]))])
'''


def _stopped_run(tmp_path, env):
    """Run [a fake long step, a marker step] through execute in a driver; SIGUSR1 its whole process group, as timeout does."""
    import signal, subprocess, time
    (tmp_path/'step.py').write_text(FAKE_STEP); (tmp_path/'driver.py').write_text(DRIVER)
    steps = [dict(argv=[sys.executable, str(tmp_path/'step.py'), str(tmp_path)], env=env, cwd=str(tmp_path), writes={}),
             dict(argv=[sys.executable, '-c', f'open({str(tmp_path/"second")!r}, "w")'], env={}, cwd=str(tmp_path), writes={})]
    driver = subprocess.Popen([sys.executable, str(tmp_path/'driver.py'), str(ROOT/'experiments'), json.dumps(steps)],
                              start_new_session=True, stderr=subprocess.PIPE, text=True)
    for _ in range(600):
        if (tmp_path/'ready').exists(): break
        time.sleep(0.05)
    os.killpg(driver.pid, signal.SIGUSR1)
    _, err = driver.communicate(timeout=60)
    return driver.returncode, (tmp_path/'seen').read_text(), (tmp_path/'second').exists(), err


def test_a_stop_reaches_the_step_once_and_ends_the_run(tmp_path):
    code, seen, second, err = _stopped_run(tmp_path, {})
    assert code == 75 and seen == 'SIGUSR1' and not second  # forwarded once, waited for, nothing started after it
    assert '[runner] SIGUSR1: stopping the running step' in err and 'the step exited 75' in err


def test_a_trainer_is_stopped_through_its_stop_file(tmp_path):
    stop = tmp_path/'operations/stop.json'; stop.parent.mkdir(); stop.write_text('{}')  # a stale request is removed first
    code, seen, second, _ = _stopped_run(tmp_path, dict(SSA_STOP_FILE=str(stop)))
    assert code == 75 and seen == ' file' and not second and json.loads(stop.read_text()) == dict(reason='SIGUSR1')


def test_a_failing_step_ends_the_run_with_its_code():
    import signal
    before = signal.getsignal(signal.SIGUSR1)
    with pytest.raises(SystemExit) as stop:
        C.execute([(None, [dict(argv=[sys.executable, '-c', 'raise SystemExit(3)'], env={}, cwd=str(ROOT), writes={})])])
    assert stop.value.code == 3 and signal.getsignal(signal.SIGUSR1) is before


def test_training_steps_name_their_stop_routes(tmp_path, monkeypatch):
    from torch.distributed.run import get_args_parser
    default = get_args_parser().get_default('signals_to_handle')
    assert C.TORCHRUN_SIGNALS == default+',SIGUSR1'  # torchrun's own defaults, plus SIGUSR1
    monkeypatch.setenv('PET_SIGNALS_TO_HANDLE', C.TORCHRUN_SIGNALS)
    assert get_args_parser().parse_args(['--standalone', 'x.py']).signals_to_handle == C.TORCHRUN_SIGNALS
    O = (tmp_path/'O').resolve()
    build, run = _plan('posttrain/refine/ssa', tmp_path)
    assert run['env']['PET_SIGNALS_TO_HANDLE'] == C.TORCHRUN_SIGNALS and 'PET_SIGNALS_TO_HANDLE' not in build['env']
    assert run['env']['SSA_STOP_FILE'] == str(O/'posttrain/refine/ssa/runs/operations/refine-ssa/stop.json')
    (pretrain,) = _plan('pretrain/ssa', tmp_path)
    assert pretrain['env']['PET_SIGNALS_TO_HANDLE'] == C.TORCHRUN_SIGNALS and 'SSA_STOP_FILE' not in pretrain['env']


def test_parent_readouts_stay_out_of_the_stage_run_directory(tmp_path):
    # A parent readout can run before its stage trains, and a fresh run's directory must start empty.
    from needle_task.slm.posttrain import evaluation_output
    run = tmp_path/'runs'/'pilot-transformer-2k'
    entry = dict(evaluations=[dict(output=str(run/'evaluation-000.json'))])
    assert evaluation_output(entry, 0) == run/'evaluation-000.json'
    assert evaluation_output(entry, 0, 1560) == run/'evaluation-000-step00001560.json'
    parent = evaluation_output(entry, 0, 'parent')
    assert parent == tmp_path/'runs'/'pilot-transformer-2k-parent'/'evaluation-000-parent.json'
    assert run not in parent.parents
