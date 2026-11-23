"""Configs of the 400M experiments that only evaluate finished checkpoints: training-free KV eviction
(eval/eviction/<model>/<policy>) and the language-modeling diagnostics (diagnostics/<name>/<model>). Their commands
carry the settings of the recorded runs, and every diagnostic script runs end to end on tiny checkpoints."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
sys.path.insert(0, str(ROOT))
import config_400m as C  # noqa: E402

# The recorded eviction runs: the full-attention Transformers after the k-hop stage (update 880), the 8K cells of
# the stage's suite each policy wrote (k-hop 0, MKVT 8K, MQAR, RULER 8K), and the settings each result records.
MODELS = {'transformer-2k': 'posttrain/khop/transformer-2k/extra880', 'transformer-8k': 'posttrain/khop/transformer-8k/extra880'}
MKVT, MQAR, RULER = [5, 8, 11, 14, 17, 20], list(range(21, 29)), list(range(34, 59, 2))
CELLS = dict(full=[0]+MKVT, streaming_llm=[0]+MKVT+MQAR+RULER, h2o=[0]+MKVT+MQAR+RULER, tova=[0]+MKVT+MQAR+RULER,
             snapkv=[0]+MKVT+RULER, h2o_paper=[0]+MKVT+RULER, tova_paper=[0]+MKVT+MQAR+RULER)
CHUNKED = dict(chunk=16, mem_chunks=34, pool=7, window_chunks=1)
SETTINGS = {**{p: dict(policy=p, **CHUNKED) for p in ('full', 'streaming_llm', 'h2o', 'tova', 'snapkv')},
            'h2o_paper': dict(policy='h2o_paper', cache_fraction=0.2, heavy_share=0.5, of='prompt',
                              prompt='dense, then select', scope='head', unit='token'),
            'tova_paper': dict(policy='tova_paper', cache_fraction=0.125, of='context', prompt='streamed', scope='layer',
                               unit='token')}
EVICTION = [f'eval/eviction/{m}/{p.replace("_", "-")}' for m in MODELS for p in CELLS]
CORPUS = {'corpus': '@data:language-test'}
DIAGNOSTICS = {  # id: (script, checkpoint config, arguments), as the recorded runs ran them
    'diagnostics/distance-cap/ssa-trainable': ('distance_cap', 'posttrain/khop/ssa-trainable/extra880',
                                               ['--contexts', '2048', '8192', '--unbound-cap', '8192', '--cap', '2032']),
    'diagnostics/distance-cap/transformer-2k': ('distance_cap', 'posttrain/khop/transformer-2k/extra880',
                                                ['--contexts', '2048', '8192', '--unbound-cap', '8192', '--cap', '2032']),
    'diagnostics/retention-probe/ssa-pretrained': ('retention_probe', 'pretrain/ssa', ['--context', '8192']),
    'diagnostics/retention-probe/ssa-trainable': ('retention_probe', 'posttrain/khop/ssa-trainable/extra880',
                                                  ['--context', '8192']),
    'diagnostics/forced-retention/ssa-pretrained': ('forced_retention', 'pretrain/ssa',
                                                    ['--contexts', '2048', '8192', '--rules', 'swa', 'sink1_swa']),
    'diagnostics/forced-retention/ssa-trainable': ('forced_retention', 'posttrain/khop/ssa-trainable/extra880',
                                                   ['--contexts', '2048', '8192', '--rules', 'swa', 'sink1_swa']),
}
SAMPLED = [  # the 19 recorded checkpoints, in the recorded order: 8 pretrained, 2 refined SSA, 9 after the k-hop stage
    'pretrain/transformer-576', 'pretrain/transformer-2k', 'pretrain/transformer-8k', 'pretrain/gdn', 'pretrain/hola',
    'pretrain/ssa', 'pretrain/ssa-recovery-on', 'pretrain/ssa-scorer4x896', 'posttrain/refine/ssa',
    'posttrain/refine/ssa-scorer4x896', 'posttrain/khop/ssa-frozen/extra880', 'posttrain/khop/ssa-trainable/extra880',
    'posttrain/khop/transformer-576/extra880', 'posttrain/khop/transformer-2k-w576/extra880',
    'posttrain/khop/transformer-2k-w2048/extra880', 'posttrain/khop/transformer-2k/extra880',
    'posttrain/khop/transformer-8k/extra880', 'posttrain/khop/gdn/extra880', 'posttrain/khop/hola/extra880']
SAMPLING = ['--documents', '16', '--prompt-tokens', '128', '--new-tokens', '128', '--top-p', '0.9', '--temperature', '1.0',
            '--seed', '0']


def test_eviction_configs_are_the_recorded_cells():
    assert sorted(i for i in C.ids() if i.startswith('eval/eviction/')) == sorted(EVICTION)
    suite = json.loads((C.CONFIGS/'suites/extra59.json').read_text())
    assert all(C.load(m)['evaluations'] == 'extra59' and C.load(m)['expect']['max_steps'] == 880 for m in MODELS.values())
    assert suite[0]['metric'] == 'khop_whole_sequence_exact'
    for cells, metric in ((MKVT, 'mkvt_answer_exact'), (MQAR, 'mqar_query_accuracy'), (RULER, 'ruler_')):
        assert all(suite[i]['metric'].startswith(metric) and suite[i]['context_limit'] == 8192 for i in cells)
    for id in EVICTION:
        model, policy = id.split('/')[2], id.split('/')[3].replace('-', '_')
        assert C.load(id) == dict(id=id, kind='eval', train=MODELS[model], step='final', kv_eviction=policy,
                                  indices=CELLS[policy], predictions=[0])
        assert C.deps(id) == [(MODELS[model], 'done')]


def test_eviction_settings_are_the_recorded_ones():
    from needle_task.slm.kv_evict import eviction_settings
    assert {p: eviction_settings(p) for p in CELLS} == SETTINGS


def _manifest(tmp_path, train):
    """A stage manifest as build_posttraining writes it (evaluation argv from the suite), for train's final update 880."""
    from needle_task.slm.suite import evaluation_options
    run = tmp_path/'O'/train/'runs'/C.run_name(train); config = tmp_path/'run.json'
    config.write_text(json.dumps(dict(max_steps=880)))
    evaluations = []
    for i, ev in enumerate(C.suite('extra59', tmp_path/'D')):
        result = str(run/f'evaluation-{i:03d}.json')
        argv = ['task' if ev['kind'] == 'task' else 'loss', '--checkpoint', str(run/'latest.pt'), '--device', 'cuda',
                '--output', result]
        for k, v in evaluation_options(ev).items():
            flag = '--'+k.replace('_', '-')
            argv += [flag if v else '--no-'+k.replace('_', '-')] if isinstance(v, bool) else [flag, str(v)]
        evaluations.append(dict(spec=ev, identity=f'{i:064x}', output=result, argv=argv))
    entry = dict(name=C.run_name(train), config=str(config), config_identity='c'*64, output=str(run),
                 parent=dict(path='/parent.pt', sha256='p'*64), training_data=dict(identity='t'*64), evaluations=evaluations)
    return dict(runs=[entry])


def _recorded(ev, policy, index, checkpoint, output):
    """The command the recorded eviction pipeline issued for one cell."""
    from needle_task.slm.suite import evaluation_options
    cmd = ['task', '--checkpoint', checkpoint, '--device', 'cuda', '--output', output, '--expected-step', '880',
           '--expected-data-identity', ev['identity'], '--kv-eviction', policy] + (['--include-predictions'] if index == 0 else [])
    for key, value in evaluation_options(ev['spec']).items():
        flag = '--'+key.replace('_', '-')
        cmd += [flag if value else '--no-'+key.replace('_', '-')] if isinstance(value, bool) else [flag, str(value)]
    return cmd


def _flags(argv):
    """{flag: value} of an evaluate argv (True for a switch), after its subcommand."""
    out, i = {}, 1
    while i < len(argv):
        switch = i+1 == len(argv) or argv[i+1].startswith('--')
        out[argv[i]] = True if switch else argv[i+1]; i += 1 if switch else 2
    return out


@pytest.mark.parametrize('id', EVICTION)
def test_eviction_commands_are_the_recorded_commands(id, tmp_path):
    c, O = C.load(id), (tmp_path/'O').resolve()
    manifest = _manifest(tmp_path, c['train'])
    pins = {'--expected-config-identity': 'c'*64, '--expected-parent-sha256': 'p'*64,
            '--expected-training-corpus-identity': 't'*64}  # the release's plan adds only these checks
    for i in c['indices']:
        argv = C._evicted_argv(c, O, i, manifest)
        ev, output = manifest['runs'][0]['evaluations'][i], str(O/id/f'evaluation-{i:03d}.json')
        recorded = _recorded(ev, c['kv_eviction'], i, str(Path(manifest['runs'][0]['output'])/'latest.pt'), output)
        assert argv[0] == recorded[0] == 'task' and _flags(argv) == {**_flags(recorded), **pins}
    steps = C.plan(id, data_dir=tmp_path/'D', output_dir=tmp_path/'O')
    assert [s['argv'][1:] for s in steps] == [[str(ROOT/'experiments/config_400m.py'), 'evaluate-evicted', id, '--index', str(i),
                                               '--output-dir', str(O)] for i in c['indices']]


def test_evaluate_evicted_runs_the_planned_command_and_results_are_checked(tmp_path, monkeypatch):
    from needle_task.slm import evaluate, posttrain
    from needle_task.slm.kv_evict import eviction_settings
    id = 'eval/eviction/transformer-8k/h2o'; c, O = C.load(id), (tmp_path/'O').resolve()
    manifest = _manifest(tmp_path, c['train']); path = O/c['train']/'plan/manifest.json'
    path.parent.mkdir(parents=True); path.write_text(json.dumps(manifest))
    seen = []
    monkeypatch.setattr(posttrain, 'verify_plan', lambda p, name: seen.append((Path(p), name)) or manifest)
    monkeypatch.setattr(evaluate, 'main', lambda argv: seen.append(argv))
    C.main(['evaluate-evicted', id, '--index', '21', '--output-dir', str(tmp_path/'O')])
    assert seen == [(path, C.run_name(c['train'])), C._evicted_argv(c, O, 21, manifest)]
    (index, result, _), *_ = [r for r in C._eval_results(c, O) if r[0] == 21]
    assert result == O/id/'evaluation-021.json' and not C._written(c, O, index, result, None)
    record = dict(checkpoint=dict(path=str((O/c['train']/'runs'/C.run_name(c['train'])/'latest.pt').resolve()), step=880),
                  kv_eviction=eviction_settings('h2o'))
    result.write_text(json.dumps(record)); assert C._written(c, O, index, result, None)
    result.write_text(json.dumps(dict(record, kv_eviction=eviction_settings('tova'))))
    with pytest.raises(SystemExit, match='move it aside'): C._written(c, O, index, result, None)


def test_diagnostic_configs_and_commands(tmp_path):
    expected = {**DIAGNOSTICS, 'diagnostics/sample-text/all-models': ('sample_text', None, SAMPLING)}
    ours = [i for i in C.ids() if i.split('/')[:2] in (['diagnostics', d] for d in
                                                       ('distance-cap', 'retention-probe', 'forced-retention', 'sample-text'))]
    assert sorted(ours) == sorted(expected)
    D, O = (tmp_path/'D').resolve(), (tmp_path/'O').resolve()
    for id, (script, train, args) in expected.items():
        c = C.load(id); trains = {'checkpoint': train} if train else {t.replace('/', '-'): t for t in SAMPLED}
        assert c == dict(id=id, kind='diagnostic', entry=f'experiments/diagnostics/{script}.py', checkpoints=trains, data=CORPUS,
                         args=args, outputs={'distance_cap': ['summary.json'], 'forced_retention': ['summary.json'],
                                             'retention_probe': ['summary.json', 'overlap-by-step.npz'],
                                             'sample_text': ['samples.md']}[script])
        (step,) = C.plan(id, data_dir=D, output_dir=O)
        assert step['argv'][1:] == [str(ROOT/c['entry']), *[x for f, t in trains.items() for x in ('--'+f, str(C._checkpoint(t, O)))],
                                    '--corpus', str(D/'language-test'), *args, '--output', str(O/id)]
        assert C.deps(id) == [('data/language-test', 'done'), *[(t, 'done') for t in trains.values()]]


# ---- the scripts, end to end on tiny checkpoints (CPU) ----

@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    from needle_task.slm.data import write_corpus
    from needle_task.slm.train import train
    from test_slm_train import run_config, ssa_policy
    root = tmp_path_factory.mktemp('tiny')
    write_corpus(root/'data', [list(range(32))*16], vocab_size=32, provenance={})
    write_corpus(root/'test', [[(7*i+j) % 31+1 for j in range(40)] for i in range(3)], vocab_size=32, provenance={})
    for arch in ('ssa', 'transformer'):
        cfg = run_config(root, arch)
        cfg.update(context=16, total_tokens=250, global_batch_tokens=64, ssa_training=ssa_policy() if arch == 'ssa' else None)
        train(cfg, root/arch, device='cpu')
    return root


@pytest.mark.parametrize('arch', ['ssa', 'transformer'])
def test_distance_cap_script(tiny, tmp_path, arch):
    from experiments.diagnostics import distance_cap
    distance_cap.main(['--checkpoint', str(tiny/arch/'latest.pt'), '--corpus', str(tiny/'test'), '--contexts', '8', '16',
                       '--unbound-cap', '16', '--cap', '4', '--device', 'cpu', '--output', str(tmp_path)])
    s = json.loads((tmp_path/'summary.json').read_text())
    assert sorted(s['results']) == [f'{c}/{v}' for c in (16, 8) for v in ('capped', 'native', 'unbound')]
    for c in (8, 16):  # the cap that never binds is the path control
        assert s['results'][f'{c}/unbound']['nll'] == pytest.approx(s['results'][f'{c}/native']['nll'], rel=1e-5)
    assert {p.name for p in tmp_path.glob('*.npz')} == {f'{c}-{v}.npz' for c in (8, 16) for v in ('native', 'unbound', 'capped')}


def test_retention_probe_script(tiny, tmp_path, monkeypatch):
    from experiments.diagnostics import retention_probe as script
    from needle_task.slm import retention_probe
    monkeypatch.setattr(script, 'LAYOUT', (2, 2, 0)); monkeypatch.setattr(retention_probe, 'SURVIVAL_HORIZON', 2)
    script.main(['--checkpoint', str(tiny/'ssa/latest.pt'), '--corpus', str(tiny/'test'), '--context', '16',
                 '--device', 'cpu', '--output', str(tmp_path)])
    s = json.loads((tmp_path/'summary.json').read_text())
    assert s['sequences'] == 7 and 0 <= s['window_overlap'] <= 1 and s['window_chunks'] == 1   # 120 tokens: 7 full windows
    with pytest.raises(ValueError, match='layout'):
        monkeypatch.setattr(script, 'LAYOUT', (34, 16, 0)); script.main(['--checkpoint', str(tiny/'ssa/latest.pt'),
            '--corpus', str(tiny/'test'), '--context', '16', '--device', 'cpu', '--output', str(tmp_path)])


def test_forced_retention_script(tiny, tmp_path, monkeypatch):
    from experiments.diagnostics import forced_retention as script
    monkeypatch.setattr(script, 'LAYOUT', (2, 2, 1, 0))
    script.main(['--checkpoint', str(tiny/'ssa/latest.pt'), '--corpus', str(tiny/'test'), '--contexts', '8', '16',
                 '--rules', 'swa', 'sink1_swa', '--device', 'cpu', '--output', str(tmp_path)])
    s = json.loads((tmp_path/'summary.json').read_text())
    from needle_task.slm.data import TokenCorpus
    from needle_task.slm.evaluate import heldout_nll, load_checkpoint_model
    model, _ = load_checkpoint_model(tiny/'ssa/latest.pt')
    for c in ('8', '16'):
        r = s['results'][c]
        assert set(r) == {'learned', 'learned_forced_path', 'swa', 'sink1_swa', 'targets', 'path_control_relative_nll_difference'}
        assert r['path_control_relative_nll_difference'] < 1e-5   # the forced read reproduces the learned read
        native = heldout_nll(model, TokenCorpus(tiny/'test'), batch_rows=1, context=int(c), device='cpu')
        assert r['targets'] == native['targets'] and r['learned']['nll'] == pytest.approx(native['nll'], rel=1e-5)
