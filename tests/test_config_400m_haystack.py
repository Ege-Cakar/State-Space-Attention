"""configs/400m, k-hop inside 8K inputs: every stage derives to its recorded snapshot, the chain is in dependency
order, and the runner plans the data, training, decoding and probe commands."""
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
import config_400m as C  # noqa: E402

DATA = '/DATA'
MODELS = ('ssa-trainable', 'transformer-576', 'transformer-8k', 'gdn', 'hola')
ARMS = ('from-mixed', 'from-khop', 'from-mixed-continued')
STAGES = [f'posttrain/haystack/{m}/{a}' for m in MODELS for a in ARMS]
EVALS = ['eval/haystack/'+s.split('/', 2)[2] for s in STAGES]
DATA_IDS = ['data/khop-haystack-filler', 'data/khop-haystack', 'data/khop-haystack-fresh-filler', 'data/khop-haystack-fresh']
PROBE = 'diagnostics/haystack-probe/ssa-trainable'


def test_inventory():
    assert sorted(i for i in C.ids() if 'haystack' in i) == sorted(STAGES+EVALS+DATA_IDS+[PROBE])


@pytest.mark.parametrize('id', STAGES)
def test_stage_derives_to_its_recorded_snapshot(id):
    from needle_task.slm import khop_haystack as hay
    from needle_task.slm.train import validate_run
    c, derived = C.load(id), C.chain(id, DATA)
    assert C.mask(derived, DATA) == c['expect']
    assert C.digest(C.comparable(c['expect'], id)) == c['recorded_digest']
    assert validate_run(derived).steps == 1760 == c['readouts'][-1] and hay.validate_config(derived)
    marker = derived['protocol']['khop_haystack']
    model, arm = id.split('/')[2:]
    assert marker['version'] == {'from-mixed': hay.VERSION, 'from-khop': hay.FROM_KHOP, 'from-mixed-continued': hay.CONTINUE}[arm]
    assert C.load(id)['parent'] == {'from-mixed': C.load(f'posttrain/khop/{model}/original')['parent'],
                                    'from-khop': f'posttrain/khop/{model}/extra880',
                                    'from-mixed-continued': f'posttrain/haystack/{model}/from-mixed'}[arm]
    if arm != 'from-mixed-continued':  # pinned to the first k-hop tranche's derived config
        assert json.loads(marker['reference_config_json']) == C.chain(f'posttrain/khop/{model}/original', DATA)
    if arm == 'from-khop': assert json.loads(marker['start_config_json']) == C.chain(c['parent'], DATA)
    if arm == 'from-mixed-continued': assert json.loads(marker['stage_config_json']) == C.chain(c['parent'], DATA)
    assert derived['data'] == f'{DATA}/khop-haystack{"" if arm == "from-mixed" else "-fresh"}/data/train'


@pytest.mark.parametrize('id', [s for s in STAGES if s.endswith('/from-mixed') or s.endswith('/from-khop')] + [STAGES[2]])
def test_build_derives_from_the_parent_checkpoint(id, tmp_path, monkeypatch):
    """build: the stage from a stand-in parent checkpoint, with the parent and reference checks of the library."""
    import torch
    from needle_task.slm import data, posttrain
    from needle_task.slm import khop_haystack as hay
    c = C.load(id); parent = C.chain(c['parent'], DATA); start = c['args']['start']
    stored = hay.PARENT_READER_SCALE['reader_lr_ablation' if 'ssa' in id else 'lr_history_match'] if start == 'mixed' else None
    scales = dict(reader_lr_scale=stored or parent['protocol']['refinement']['reader_lr_scale'], scorer_lr_scale=1.)
    roles = ('reader', 'scorer') if parent['model']['architecture'] == 'ssa' else ('reader',)
    ck = dict(config=parent, model={'reader.w': torch.arange(4.)}, step=parent['max_steps'], total_steps=parent['max_steps'],
              examples=parent['max_steps']*64, window_rows=0, rank_states=[dict(recovery_buffer=[])], hard_steps=parent['max_steps'],
              provenance=dict(corpus='e'*64),
              optimizer=dict(param_groups=[dict(group_name=f'{r}_{k}', lr_scale=scales[f'{r}_lr_scale']) for r in roles for k in ('decay', 'no_decay')]))
    path = C._checkpoint(c['parent'], tmp_path/'O'); path.parent.mkdir(parents=True); torch.save(ck, path)
    if 'reference' in c['args']:  # the reference stage's built config: derived from the same parent checkpoint
        from needle_task.slm.staged_refinement import reader_hash_from_checkpoint
        pins = dict(reader=reader_hash_from_checkpoint(ck), parent_corpus='e'*64, corpus=lambda ref: 'f'*64)
        reference = C.load(c['args']['reference']); origin = C.chain(reference['parent'], DATA)
        config = tmp_path/'reference.json'; config.write_text(json.dumps(C.derive(reference, origin, pins, data_dir=DATA, wandb=origin['wandb'])))
        manifest = tmp_path/'O'/c['args']['reference']/'plan/manifest.json'; manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(dict(runs=[dict(config=str(config))])))
    monkeypatch.setattr(data, 'ExampleCorpus', lambda root, verify=False: SimpleNamespace(identity='f'*64))
    built = []
    monkeypatch.setattr(posttrain, 'build_posttraining', lambda spec, destination: built.append(spec) or [])
    C.build(id, data_dir=DATA, output_dir=tmp_path/'O')
    (spec,) = built; run = spec['runs'][0]
    assert spec['nproc_per_node'] == 2 and run['config']['micro_batch_size'] == 1 and len(run['evaluations']) == 2
    assert [e['data'] for e in run['evaluations']] == [f'{DATA}/khop-haystack/data/test-start', f'{DATA}/khop-haystack/data/test-uniform']


def test_dependency_order():
    target = 'eval/haystack/ssa-trainable/from-mixed-continued'
    nodes = C.order([target]); position = {id: i for i, (id, _) in enumerate(nodes)}; need = dict(nodes)
    assert all(position[d] < position[id] for id, _ in nodes for d, _ in C.deps(id)) and nodes[-1] == (target, 'done')
    chain = ['posttrain/refine/ssa', 'posttrain/haystack/ssa-trainable/from-mixed', 'posttrain/haystack/ssa-trainable/from-mixed-continued']
    assert [position[i] for i in chain] == sorted(position[i] for i in chain) and {need[i] for i in chain} == {'done'}
    assert need['posttrain/khop/ssa-trainable/original'] == 'plan'  # the reference: only its built config is read
    assert set(DATA_IDS) <= set(need) and position['data/khop-haystack-filler'] < position['data/khop-haystack'] \
        < position['data/khop-haystack-fresh-filler'] < position['data/khop-haystack-fresh']
    khop = dict(C.deps('posttrain/haystack/gdn/from-khop'))
    assert khop['posttrain/khop/gdn/extra880'] == 'done' and khop['posttrain/khop/gdn/original'] == 'plan'
    assert dict(C.deps(PROBE)) == {'data/khop-haystack': 'done', 'posttrain/haystack/ssa-trainable/from-mixed': 'done',
                                   'eval/haystack/ssa-trainable/from-mixed': 'done'}


def test_data_configs_and_plans(tmp_path):
    D = (tmp_path/'D').resolve()
    for id in DATA_IDS:
        c = C.load(id); name = id.split('/')[1]
        assert c['producer'] == 'khop_haystack' and all(k.startswith(name+'/') and re.fullmatch('[0-9a-f]{64}', v)
                                                         for k, v in c['content_digests'].items())
        produce, check = C.plan(id, data_dir=D, output_dir=tmp_path/'O', tokenizer='/tok')
        spec = D/f'{name}.spec.json'
        assert produce['argv'][1:] == [str(ROOT/'experiments/slm/khop_haystack_data.py'), '--spec', str(spec), '--tokenizer', '/tok',
                                       '--output', str(D/name)]
        assert json.loads(produce['writes'][str(spec)]) == C.resolve(c['spec'], D) and check['argv'][2] == 'verify-data'
    assert sorted(C.load('data/khop-haystack')['content_digests']) == [f'khop-haystack/data/{s}' for s in ('test-start', 'test-uniform', 'train')]
    with pytest.raises(ValueError, match='--tokenizer'):
        C.plan('data/khop-haystack', data_dir=D, output_dir=tmp_path/'O')


def _fake_tokenizer(monkeypatch):
    from test_khop_data import BPE
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: BPE())))
    return str(100+ord('~'))


@pytest.mark.parametrize('id', EVALS)
def test_decoding_plans_use_the_recorded_decoder(id, tmp_path, monkeypatch):
    null = _fake_tokenizer(monkeypatch); D, O = (tmp_path/'D').resolve(), (tmp_path/'O').resolve()
    c = C.load(id); steps = C.plan(id, data_dir=D, output_dir=O, tokenizer='/tok')
    decoder = {'ssa-trainable': 'auto', 'hola': 'full_prefix_recompute'}.get(id.split('/')[2], 'kv_cache')
    checkpoint = O/c['train']/'runs'/C.run_name(c['train'])/'latest.pt'
    for s, test in zip(steps, ('test-start', 'test-uniform'), strict=True):
        data = str(D/'khop-haystack/data'/test)
        assert s['argv'][1:] == ['-m', 'needle_task.slm.evaluate_with_hops', '--sidecar', str(O/id/f'{test}-per-hop.json'), '--null-id', null,
            '--data', data, '--', 'task', '--checkpoint', str(checkpoint), '--data', data, '--device', 'cuda', '--output', str(O/id/f'{test}.json'),
            '--metric', 'khop_whole_sequence_exact', '--max-new-tokens', '256', '--context-limit', '8192', '--generation-length',
            'reference_length', '--no-skip-special-tokens', '--include-predictions', '--generation-strategy', decoder, '--expected-step', '1760']


def test_decoded_results_complete_the_evaluation(tmp_path):
    from needle_task.slm.data import file_hash
    D, O = (tmp_path/'D').resolve(), (tmp_path/'O').resolve(); id = 'eval/haystack/gdn/from-mixed'; c = C.load(id)
    status = lambda: C.status(id, 'done', data_dir=D, output_dir=O)
    assert status() == (False, '2 of 2 results to write')
    checkpoint = str(O/c['train']/'runs'/C.run_name(c['train'])/'latest.pt')
    (O/id).mkdir(parents=True)
    for test in c['tests']:
        result = O/id/f'{test}.json'; result.write_text(json.dumps(dict(checkpoint=dict(path=checkpoint, step=1760))))
        (O/id/f'{test}-per-hop.json').write_text(json.dumps(dict(official_result_sha256=file_hash(result))))
    assert status() == (True, '') and C.plan(id, data_dir=D, output_dir=O) == []
    (O/id/'test-start.json').write_text(json.dumps(dict(checkpoint=dict(path=checkpoint, step=880))))
    with pytest.raises(SystemExit, match='records checkpoint'):
        status()


def test_probe_plan(tmp_path):
    D, O = (tmp_path/'D').resolve(), (tmp_path/'O').resolve()
    (step,) = C.plan(PROBE, data_dir=D, output_dir=O, tokenizer='/tok')
    train = 'posttrain/haystack/ssa-trainable/from-mixed'
    assert step['argv'][1:] == [str(ROOT/'experiments/diagnostics/khop_haystack_probe.py'),
        '--checkpoint', str(O/train/'runs'/C.run_name(train)/'latest.pt'), '--test-start', str(D/'khop-haystack/data/test-start'),
        '--test-uniform', str(D/'khop-haystack/data/test-uniform'), '--evaluation', str(O/'eval/haystack/ssa-trainable/from-mixed'),
        '--tokenizer', '/tok', '--rows', '192', '--output', str(O/PROBE)]
    assert C.status(PROBE, 'done', data_dir=D, output_dir=O) == (False, '2 of 2 outputs to write')


@pytest.mark.parametrize('target', ['eval/haystack/transformer-8k/from-khop', PROBE])
def test_run_chain_dry_run(target, tmp_path, monkeypatch, capsys):
    _fake_tokenizer(monkeypatch)
    C.main(['run-chain', target, '--data-dir', str(tmp_path/'D'), '--output-dir', str(tmp_path/'O'), '--dry-run',
            '--tokenizer', '/tok', '--ruler-root', '/ruler'])
    lines = capsys.readouterr().out.splitlines(); n = len(C.order([target]))
    assert lines[0] == f'{target}: {n} configs in dependency order, {n} to run' and f'== {target}' in lines
    assert not (tmp_path/'O').exists() and not (tmp_path/'D').exists()


def test_corpora_producer(tmp_path):
    """The corpora step on small inputs: sources new against the priors (followed transitively) and the earlier group,
    alternating training placements, paired test sets on the same filler windows."""
    import importlib.util
    import numpy as np
    from test_khop_data import BPE, PROOF, corpus
    from needle_task.slm import higher_hop
    from needle_task.slm.data import ExampleCorpus, write_corpus
    from needle_task.slm.mix import _records
    from needle_task.slm.prepare import _write_supervised
    from needle_task.slm.symbol_encoding import TOKENIZER, encode_row
    spec = importlib.util.spec_from_file_location('haystack_data', ROOT/'experiments/slm/khop_haystack_data.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    first = list(higher_hop.generate_rows(2, 400, set()))  # the seed-400 group's first draws: held by a transitive prior
    inner = corpus(tmp_path/'p/inner', first)
    _write_supervised(tmp_path/'p/outer', (encode_row(r, PROOF) for r in higher_hop.generate_rows(3, 7, set())), vocab_size=32000,
                      provenance=dict(split='test', tokenizer=TOKENIZER, prior_corpora={inner: ExampleCorpus(inner).identity}))
    for name in ('train', 'eval'):
        write_corpus(tmp_path/'filler'/name, [np.arange(1000, 1000+4*7676)], vocab_size=32000, provenance=dict(split='train'))
    group = lambda seed, n, *corpora: dict(seed=seed, examples=n, corpora=[dict(name=c, filler=str(tmp_path/'filler'/f), offset_seed=s, placements=p)
                                                                          for c, f, s, p in corpora])
    module.corpora(dict(priors=[str(tmp_path/'p/outer')], sources=[
        group(400, 4, ('train', 'train', 410, ['start', 'uniform'])),
        group(401, 2, ('test-start', 'eval', 411, ['start']), ('test-uniform', 'eval', 411, ['uniform']))]), tmp_path/'out', BPE())
    rows = {n: _records(ExampleCorpus(tmp_path/'out/data'/n, verify=True)) for n in ('train', 'test-start', 'test-uniform')}
    sources = {n: [r['prompt'] for r in rs] for n, rs in rows.items()}
    assert not {r['prompt'] for r in first} & set(sources['train']) and not set(sources['train']) & set(sources['test-start'])
    assert sources['test-start'] == sources['test-uniform'] and [r['haystack']['placement'] for r in rows['train']] == ['start', 'uniform']*2
    assert [r['haystack']['filler_start'] for r in rows['test-start']] == [r['haystack']['filler_start'] for r in rows['test-uniform']]
    assert all(r['haystack']['block_offset'] == 0 for r in rows['test-start'])
    manifest = ExampleCorpus(tmp_path/'out/data/test-uniform').manifest
    assert manifest['tokens'] == 2*8192 and manifest['provenance']['test_set'] == 'test-uniform' and manifest['provenance']['source_seed'] == 401
    complete = json.loads((tmp_path/'out/complete.json').read_text())
    assert complete['excluded_historical_sources'] == 5 and set(complete['prior_corpora']) == {inner, str(tmp_path/'p/outer')}
