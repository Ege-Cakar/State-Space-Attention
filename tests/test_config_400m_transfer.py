"""configs/400m scorer-transfer configs: the graph, the planned commands of every new kind, completion, and the
run-time subcommands (build, build-hf, train-hf, evaluate-transfer, evaluate-hf) on stand-in checkpoints."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
import config_400m as C  # noqa: E402

DATA = '/DATA'
TX = 'posttrain/scorer-retrofit/transformer-2k/m34-w1'
QB = 'hf/train/qwen3-1.7b-base'
HF_EVAL = [f'hf/eval/{m}/{s}' for m in ('qwen3-1.7b-base', 'qwen3-1.7b', 'gemma-4-e2b') for s in ('full-attention', 'm34-w1/7800', 'm22-w13/7800')]
NEW = {'data': ['data/qwen-ruler-pilot', 'data/qwen-ruler-refine', 'data/qwen-ruler-test'], 'posttrain': [TX+'/pilot', TX+'/continue'],
       'eval': [f'eval/scorer-retrofit/transformer-2k/m34-w1/continue/6240',
                *(f'eval/scorer-transfer/transformer-2k/{e}-embeddings' for e in ('ssa', 'transformer'))],
       'hf_train': [f'{QB}/{l}/stage{s}' for l in ('m34-w1', 'm22-w13') for s in (1, 2)], 'hf_eval': HF_EVAL}
LABELS = sorted(f'{t}-c{c}-test' for t in ('cwe', 'fwe', 'qa_1', 'qa_2', 'vt', 'niah_multiquery', 'niah_multivalue',
                *(f'niah_single_{i}' for i in (1, 2, 3)), *(f'niah_multikey_{i}' for i in (1, 2, 3))) for c in (4096, 8192))


def test_inventory_and_graph():
    for kind, ids in NEW.items():
        assert all(C.load(i)['kind'] == kind for i in ids)
    assert sorted(i for i in C.ids() if i.startswith(('hf/', 'eval/scorer-', 'posttrain/scorer-', 'data/qwen-'))) == sorted(sum(NEW.values(), []))
    deps = lambda id: dict(C.deps(id))
    assert deps('data/qwen-ruler-test') == {'data/posttrain-v1': 'done'} == deps('hf/eval/qwen3-1.7b-base/full-attention')
    assert deps('data/qwen-ruler-refine') == {'data/refine-allfresh': 'done', 'data/posttrain-v1': 'done'}
    assert deps(TX+'/pilot')['posttrain/khop/transformer-2k/extra880'] == 'done' and 'posttrain/pilot/ssa-equal-recovery' not in deps(TX+'/pilot')
    assert deps('eval/scorer-transfer/transformer-2k/ssa-embeddings') == {'posttrain/refine/ssa': 'done', 'posttrain/khop/transformer-2k/extra880': 'done'}
    assert deps(f'{QB}/m34-w1/stage1') == {'data/qwen-ruler-pilot': 'done'}                # its recipe is derived, not trained
    assert deps(f'{QB}/m34-w1/stage2') == {'data/qwen-ruler-refine': 'done', f'{QB}/m34-w1/stage1': 'done'}
    assert deps('hf/eval/gemma-4-e2b/m22-w13/7800') == {'data/qwen-ruler-test': 'done', f'{QB}/m22-w13/stage2': 'done'}
    nodes = C.order(['hf/eval/gemma-4-e2b/m34-w1/7800'])
    assert {i for i, _ in nodes if not i.startswith('data/')} == {f'{QB}/m34-w1/stage1', f'{QB}/m34-w1/stage2', 'hf/eval/gemma-4-e2b/m34-w1/7800'}


def test_qwen_configs_name_the_recorded_reader_and_the_pilot_recipe():
    for layout, (M, w) in (('m34-w1', (34, 1)), ('m22-w13', (22, 13))):
        cfg = C.chain(f'{QB}/{layout}/stage1', DATA)
        assert cfg['model']['reader'] == dict(C._input('qwen3_1p7b_base_reader.json'), mem_chunks=M, window_chunks=w)
        assert cfg['data'] == C.resolve('@data:qwen-ruler-pilot/train', DATA) and cfg['context'] == 8192
        assert C.chain(f'{QB}/{layout}/stage2', DATA)['data'] == C.resolve('@data:qwen-ruler-refine/train', DATA)


def _plan(id, tmp_path, **kwargs):
    return C.plan(id, data_dir=tmp_path/'D', output_dir=tmp_path/'O', **kwargs)


def test_data_plans(tmp_path):
    D = (tmp_path/'D').resolve()
    (step,) = _plan('data/qwen-ruler-pilot', tmp_path)[:1]
    assert step['argv'][1:] == ['-m', 'needle_task.slm.qwen_retrofit_data', 'train', '--source', str(D/'posttrain-v1/data/joint-s100'),
                                '--output', str(D/'qwen-ruler-pilot/train')]
    step, check = _plan('data/qwen-ruler-refine', tmp_path)
    assert step['argv'][-4:] == ['--fresh-manifest', str(D/'refine-allfresh/data/data_manifest.json'), '--pilot', str(D/'posttrain-v1/data/joint-s100')]
    assert check['argv'][2] == 'verify-data'
    step, _ = _plan('data/qwen-ruler-test', tmp_path)
    specs = json.loads(step['writes'][str(D/'qwen-ruler-test.spec.json')])
    assert step['argv'][3:] == ['tests', '--suite', str(D/'qwen-ruler-test.spec.json'), '--output', str(D/'qwen-ruler-test')]
    assert len(specs) == 26 and all(s['metric'].startswith('ruler_') and s['data'].startswith(str(D/'posttrain-v1/data/prepared')) for s in specs)
    assert sorted(k.split('/')[1] for k in C.load('data/qwen-ruler-test')['content_digests']) == LABELS


def test_training_plans(tmp_path):
    O = (tmp_path/'O').resolve()
    build, run = _plan(TX+'/continue', tmp_path)
    assert build['argv'][2:4] == ['build', TX+'/continue'] and '--nproc-per-node=2' in run['argv'] and run['argv'][-2:] == ['--retain-every', '1560']
    build, train = _plan(f'{QB}/m34-w1/stage2', tmp_path, gpus=2)
    assert build['argv'][2:4] == ['build-hf', f'{QB}/m34-w1/stage2'] and '--data-dir' in build['argv']
    assert train['argv'][1:6] == ['-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2', str(ROOT/'experiments/config_400m.py')]
    assert train['argv'][6:] == ['train-hf', f'{QB}/m34-w1/stage2', '--output-dir', str(O)]
    assert train['env']['SSA_STOP_FILE'] == str(O/QB/'m34-w1/stage2/operations/stop.json')
    assert train['env']['PYTORCH_CUDA_ALLOC_CONF'] == 'expandable_segments:True' and 'PYTORCH_CUDA_ALLOC_CONF' not in _plan(f'{QB}/m34-w1/stage1', tmp_path)[1]['env']
    (O/QB/'m34-w1/stage2/run').mkdir(parents=True); (O/QB/'m34-w1/stage2/run/latest.pt').write_bytes(b'')
    assert _plan(f'{QB}/m34-w1/stage2', tmp_path)[1]['argv'][-1] == '--resume'
    assert C._checkpoint(f'{QB}/m34-w1/stage2', O) == O/QB/'m34-w1/stage2/run/latest.pt'


def test_evaluation_plans_and_completion(tmp_path):
    D, O = (tmp_path/'D').resolve(), (tmp_path/'O').resolve()
    steps = _plan('eval/scorer-transfer/transformer-2k/transformer-embeddings', tmp_path)
    assert len(steps) == 58 and steps[5]['argv'][2:] == ['evaluate-transfer', 'eval/scorer-transfer/transformer-2k/transformer-embeddings',
                                                          '--index', '5', '--output-dir', str(O)]
    steps = _plan('hf/eval/gemma-4-e2b/m34-w1/7800', tmp_path)
    assert len(steps) == 26 and steps[3]['argv'][:4] == ['uv', 'run', '--no-project', '--no-config']
    assert steps[3]['argv'][-9:] == [str(ROOT/'experiments/config_400m.py'), 'evaluate-hf', 'hf/eval/gemma-4-e2b/m34-w1/7800', '--index', '3',
                                     '--data-dir', str(D), '--output-dir', str(O)]
    assert _plan('hf/eval/qwen3-1.7b/full-attention', tmp_path)[0]['argv'][0] == sys.executable
    id = 'hf/eval/qwen3-1.7b/m34-w1/7800'; results = C._hf_results(C.load(id), O); scorer = str(C._checkpoint(f'{QB}/m34-w1/stage2', O))
    assert [r.name for _, r in results] == [l+'.json' for l in LABELS]
    results[0][1].parent.mkdir(parents=True); results[0][1].write_text(json.dumps(dict(scorer=scorer, scorer_step=6240)))
    assert C.status(id, 'done', data_dir=D, output_dir=O) == (False, '25 of 26 results to write') and len(_plan(id, tmp_path)) == 25
    results[0][1].write_text(json.dumps(dict(scorer=scorer, scorer_step=1560)))
    with pytest.raises(SystemExit, match='records checkpoint'):
        C.status(id, 'done', data_dir=D, output_dir=O)
    id = 'eval/scorer-transfer/transformer-2k/ssa-embeddings'; result = O/id/'007.json'; result.parent.mkdir(parents=True)
    transfer = dict(scorer_source=str(C._checkpoint('posttrain/refine/ssa', O)), reader=str(C._checkpoint(C.load(id)['transfer']['reader'], O)))
    result.write_text(json.dumps(dict(transfer=dict(transfer, embeddings='source'))))
    assert C.status(id, 'done', data_dir=D, output_dir=O) == (False, '57 of 58 results to write')
    result.write_text(json.dumps(dict(transfer=dict(transfer, embeddings='reader'))))
    with pytest.raises(SystemExit, match='records'):
        C.status(id, 'done', data_dir=D, output_dir=O)


def _checkpoint(id, out, **extra):
    """A finished stand-in checkpoint of training config id, with its derived run config."""
    cfg = C.chain(id, DATA); steps = cfg['max_steps']
    ck = dict(config=cfg, step=steps, total_steps=steps, window_rows=0, rank_states=[dict(recovery_buffer=[])], provenance=dict(corpus='e'*64), **extra)
    path = C._checkpoint(id, out); path.parent.mkdir(parents=True, exist_ok=True); torch.save(ck, path)
    return path


def test_build_of_the_retrofit_pins_the_converted_reader(tmp_path, monkeypatch):
    from needle_task.slm import data, posttrain, scorer_retrofit as sr, staged_refinement
    O = tmp_path/'O'; _checkpoint('posttrain/khop/transformer-2k/extra880', O, model={'reader.w': torch.arange(4.)})
    marks = []
    monkeypatch.setattr(sr, 'reader_sha256', lambda ck, mark: marks.append(mark) or 'c'*64)
    monkeypatch.setattr(staged_refinement, 'validate_parent', lambda *a: pytest.fail('a retrofit parent is checked by scorer_retrofit'))
    monkeypatch.setattr(data, 'ExampleCorpus', lambda root, verify=False: SimpleNamespace(identity='f'*64))
    built = []
    monkeypatch.setattr(posttrain, 'build_posttraining', lambda spec, destination: built.append(spec) or [])
    C.build(TX+'/pilot', data_dir=DATA, output_dir=O)
    (spec,) = built; run = spec['runs'][0]
    assert (marks[0]['mem_chunks'], marks[0]['window_chunks'], marks[0]['chunk_size']) == (34, 1, 16)
    assert run['config']['protocol'][sr.KEY]['reader_sha256'] == 'c'*64 and 'model' not in run['config'] and len(run['evaluations']) == 58
    assert spec['parents']['parent']['stage'] == 'finetune' and spec['nproc_per_node'] == 2
    _checkpoint(TX+'/pilot', O, model={'reader.w': torch.arange(4.)})                     # the continuation reads the retrofit run
    C.build(TX+'/continue', data_dir=DATA, output_dir=O)
    assert built[1]['runs'][0]['config']['protocol']['initialization'] == sr.CONTINUATION


def test_build_hf_and_train_hf(tmp_path, monkeypatch):
    from needle_task.slm import data, train as trainer
    from needle_task.slm.data import file_hash
    O = (tmp_path/'O').resolve()
    monkeypatch.setattr(data, 'ExampleCorpus', lambda root, verify=False: SimpleNamespace(identity='f'*64))
    monkeypatch.setattr(trainer, 'source_identity', lambda: dict(commit=None, files={}))
    first, second = f'{QB}/m22-w13/stage1', f'{QB}/m22-w13/stage2'
    plan = C.build_hf(first, data_dir=DATA, output_dir=O)
    assert plan['parent'] is None and plan['corpus_identity'] == 'f'*64
    assert C.mask(json.loads((O/first/'config.json').read_text()), DATA) == C.load(first)['expect']
    policy = json.loads((O/first/'operations/io-policy.json').read_text())
    assert (policy['retain_every'], policy['output'], policy['config_identity']) == (1560, str(O/first/'run'), plan['config_identity'])
    path = _checkpoint(first, O)
    plan = C.build_hf(second, data_dir=DATA, output_dir=O)
    assert plan['parent'] == dict(path=str(path), sha256=file_hash(path)) and C.build_hf(second, data_dir=DATA, output_dir=O) == plan
    with pytest.raises(ValueError, match='different plan'):
        C.build_hf(second, data_dir=DATA, output_dir=O, micro_batch=2)
    calls = []
    monkeypatch.setattr(trainer, 'main', lambda argv: calls.append(argv))
    C.train_hf(second, O); C.train_hf(second, O, resume=True); C.train_hf(first, O)
    fresh, resumed, stage1 = calls
    assert fresh[fresh.index('--init-checkpoint')+1] == str(path) and fresh[fresh.index('--expected-parent-sha256')+1] == plan['parent']['sha256']
    assert resumed[-1] == '--resume' and '--init-checkpoint' not in resumed and '--expected-parent-sha256' in resumed
    assert '--init-checkpoint' not in stage1 and '--expected-parent-sha256' not in stage1
    assert fresh[fresh.index('--io-policy')+1] == str(O/second/'operations/io-policy.json')


def test_evaluate_subcommands_call_the_recorded_evaluators(tmp_path, monkeypatch):
    import importlib
    from needle_task.slm.data import file_hash
    O = (tmp_path/'O').resolve(); calls = {}
    for module in ('qwen_retrofit_eval', 'scorer_transfer', 'gemma_transfer'):
        monkeypatch.setattr(importlib.import_module('needle_task.slm.'+module), 'main', lambda argv, m=module: calls.setdefault(m, []).append(argv))
    from needle_task.slm import qwen_full_context_eval as full
    monkeypatch.setattr(full, 'score', lambda spec, out: calls.setdefault('full', []).append((spec, out)))
    ssa, tx = (_checkpoint(i, O, model={}) for i in ('posttrain/refine/ssa', 'posttrain/khop/transformer-2k/extra880'))
    C.evaluate_transfer('eval/scorer-transfer/transformer-2k/transformer-embeddings', 4, O)
    assert calls['scorer_transfer'][0] == ['cell-400m', '--ssa', str(ssa), '--ssa-sha', file_hash(ssa), '--transformer', str(tx),
        '--transformer-sha', file_hash(tx), '--embeddings', 'reader', '--plan', str(O/'posttrain/refine/ssa/plan/manifest.json'), '--index', '4',
        '--output-dir', str(O/'eval/scorer-transfer/transformer-2k/transformer-embeddings')]
    scorer = _checkpoint(f'{QB}/m34-w1/stage2', O); sha = file_hash(scorer)
    tests = lambda id: ['--tests', C.resolve('@data:qwen-ruler-test/tests.json', DATA), '--index', '2', '--output-dir', str(O/id)]
    for i in (0, 1, 3, 4, 6, 7): C.evaluate_hf(HF_EVAL[i], 2, data_dir=DATA, output_dir=O)      # every mode, with the M=34 scorer
    (spec, out), = calls['full']
    assert out == O/'hf/eval/qwen3-1.7b-base/full-attention' and full.label(spec) == LABELS[2] and spec['data'].startswith(C.resolve('@data:posttrain-v1', DATA))
    assert calls['qwen_retrofit_eval'] == [['--checkpoint', str(scorer), '--sha256', sha, '--step', '6240', *tests('hf/eval/qwen3-1.7b-base/m34-w1/7800')]]
    post = ['--reader-model', 'Qwen/Qwen3-1.7B', '--reader-revision', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e']
    assert calls['scorer_transfer'][1:] == [['baseline-qwen', *post, *tests('hf/eval/qwen3-1.7b/full-attention')],
        ['set-qwen', '--scorer', str(scorer), '--scorer-sha', sha, '--scorer-step', '6240', *post, *tests('hf/eval/qwen3-1.7b/m34-w1/7800')]]
    gemma = ['--gemma', 'google/gemma-4-E2B', '--gemma-revision', '433813a669639fd7eaa83155828e9000ed357d53']
    assert calls['gemma_transfer'] == [['--mode', 'baseline', *gemma, *tests('hf/eval/gemma-4-e2b/full-attention')],
        ['--mode', 'transfer', *gemma, '--scorer', str(scorer), '--scorer-sha', sha, '--scorer-step', '6240', *tests('hf/eval/gemma-4-e2b/m34-w1/7800')]]


def test_qwen_test_sets_and_the_freshness_audit(tmp_path, monkeypatch):
    """qwen_retrofit_data: the test sets of a suite and tests.json; a refinement corpus passes only a clean audit."""
    import transformers
    from needle_task.slm import qwen_retrofit_data as qd
    from needle_task.slm.data import ExampleCorpus, atomic_json
    from needle_task.slm.prepare import prepare_supervised_jsonl
    from test_qwen_retrofit import Characters, Pairs
    def corpus(path, task, split, n=3):
        rows = [dict(task=task, input_ids=[ord(c) for c in f'prompt {task} {i} answer'], prompt_length=len(f'prompt {task} {i}'),
                     outputs=['answer']) for i in range(n)]
        for r in rows: r['labels'] = [-100]*r['prompt_length'] + r['input_ids'][r['prompt_length']:]
        path.parent.mkdir(parents=True, exist_ok=True)
        (path.parent/f'{path.name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        prepare_supervised_jsonl(path.parent/f'{path.name}.jsonl', path, format='tokens', tokenizer_name='characters', tokenizer_revision='v1',
                                 split=split, vocab_size=256)
        return str(path)
    specs = [dict(kind='task', data=corpus(tmp_path/f'{t}-c{c}'/'test', t, 'test'), metric='ruler_string_match_all', max_new_tokens=8,
                  context_limit=c, protocol=dict(task=t)) for t in ('vt', 'cwe', 'fwe', 'qa_1', 'qa_2', 'niah_multiquery', 'niah_multivalue',
                  *(f'niah_single_{i}' for i in (1, 2, 3)), *(f'niah_multikey_{i}' for i in (1, 2, 3))) for c in (4096, 8192)]
    (tmp_path/'specs.json').write_text(json.dumps(specs))
    monkeypatch.setattr(transformers, 'AutoConfig', SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(vocab_size=151936)))
    monkeypatch.setattr(transformers, 'AutoTokenizer', SimpleNamespace(from_pretrained=lambda name, **k: Pairs() if 'Qwen' in name else Characters()))
    tests = qd.main(['tests', '--suite', str(tmp_path/'specs.json'), '--output', str(tmp_path/'out')])
    assert json.loads((tmp_path/'out/tests.json').read_text()) == dict(tests=tests) and sorted(tests) == LABELS
    vt = tests['vt-c4096-test']
    assert vt['identity'] == ExampleCorpus(vt['path']).identity and (vt['examples'], vt['metric'], vt['source_context_limit']) == (3, 'ruler_string_match_all', 4096)
    source, pilot = corpus(tmp_path/'fresh', 'vt', 'train'), corpus(tmp_path/'pilot', 'cwe', 'train')
    manifest = dict(mode='all-fresh', train_identity=ExampleCorpus(source).identity, parent_joint_identity=ExampleCorpus(pilot).identity,
                    tokenizer=dict(qd.SOURCE_TOKENIZER, vocab_size=32000), audit=dict(a=True, b=True))
    atomic_json(tmp_path/'manifest.json', manifest); qd.freshness_audit(tmp_path/'manifest.json', source, pilot)
    for change in (dict(mode='original-prefix'), dict(audit=dict(a=True, b=False)), dict(parent_joint_identity='0'*64)):
        atomic_json(tmp_path/'manifest.json', dict(manifest, **change))
        with pytest.raises(ValueError, match='freshness audit'):
            qd.freshness_audit(tmp_path/'manifest.json', source, pilot)
