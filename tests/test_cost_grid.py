"""experiments/diagnostics/cost_grid.py and configs/cost/: the size rule (scorer share, matched total, 576 tokens),
the recorded cell lists and settings of every cost/ run, tiny CPU cells of every kind, the re-scoring slice, the
restart guard, and the figure."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cost_grid', ROOT/'experiments/diagnostics/cost_grid.py')
cost_grid = importlib.util.module_from_spec(spec); spec.loader.exec_module(cost_grid)
CONFIGS = {p.stem: json.loads(p.read_text()) for p in (ROOT/'configs/cost').glob('*.json')}
GRID = ('3m', '25m', '85m', '314m', '400m', '1b')
CONTEXTS = (2048, 4096, 8192, 16384, 32768)
LONG = 65536


def counts(cfg):
    from needle_task.slm.models import make_model
    with torch.device('meta'):
        model = make_model(cfg)
    total = sum(p.numel() for p in model.parameters())
    return total, sum(p.numel() for p in model.scorer.parameters()) if cfg['architecture'] == 'ssa' else 0


def test_rule_reproduces_the_trained_400m_pair():
    tx, ss = cost_grid.configs('400m', 2048)
    assert (ss['scorer']['dim'], ss['scorer']['layers'], ss['reader']['d_ff']) == (640, 2, 3424)
    assert counts(tx)[0] == 400_081_920 and counts(ss)[1] == 13_799_680
    trained_tx, trained_ss = (json.loads(path.read_text())['config']['model'] for path in cost_grid.TEMPLATES.values())
    assert ss == trained_ss                                  # the pretraining configuration itself
    assert tx == dict(trained_tx, reader=dict(trained_tx['reader'], attention_window=0))


@pytest.mark.parametrize('shape', cost_grid.SHAPES)
def test_scorer_share_and_matched_total_at_every_size(shape):
    tx, ss = cost_grid.configs(shape, 8192)
    (tx_total, _), (total, scorer) = counts(tx), counts(ss)
    assert abs(scorer / total / cost_grid.SHARE - 1) < .04   # width moves in steps of 4
    assert abs(total / tx_total - 1) < .005                  # feed-forward width moves in steps of 16
    assert ss['scorer']['dim'] % 4 == 0 and ss['scorer']['layers'] == 2


def test_16_head_shape_differs_from_the_400m_layout_only_in_head_count():
    for one, other in zip(cost_grid.configs('400m', 4096), cost_grid.configs('400m-16h', 4096)):
        assert one == dict(other, reader=dict(other['reader'], n_heads=4)) and other['reader']['n_heads'] == 16
        assert counts(one) == counts(other)


@pytest.mark.parametrize('context', (*CONTEXTS, LONG))
def test_budget_is_576_tokens_at_every_context(context):
    for shape in ('3m', '1b'):
        reader = cost_grid.configs(shape, context)[1]['reader']
        assert (reader['chunk_size'], reader['mem_chunks'], reader['window_chunks'], reader['max_seq_len']) == (16, 34, 1, context)
        assert (reader['mem_chunks'] + reader['window_chunks'] + 1) * reader['chunk_size'] == 576


def recorded():
    """The cell lists and per-cell timeouts of the recorded runs, built the way each run built them."""
    train, infer = 'train-{}-t{}-{}'.format, 'infer-fast-{}-t{}-{}'.format
    long_400m = [train('400m', LONG, k) for k in ('full', 'hard')]
    long_rest = [train(s, LONG, k) for kinds in (('full', 'hard'), ('soft',)) for s in GRID for k in kinds]
    check_16h = [train('400m-16h', c, k) for c in (32768, LONG) for k in ('full', 'hard')]
    all_16h = [train('400m-16h', c, k) for kinds in (('full', 'hard'), ('soft',)) for c in (*CONTEXTS, LONG) for k in kinds]
    return {'train-grid': ([train(s, c, k) for c in CONTEXTS for s in GRID for k in ('full', 'hard', 'soft')], 900),
            'train-400m-64k': (long_400m, 1800),
            'train-grid-64k': ([c for c in long_rest if c not in long_400m], 1800),
            'train-400m-16h-32k-64k': (check_16h, 1800),
            'train-400m-16h': ([c for c in all_16h if c not in check_16h], 1800),
            'infer-grid': ([infer(s, c, k) for c in CONTEXTS for s in GRID for k in ('transformer', 'ssa-one-pass', 'ssa-block32')], 900),
            'infer-grid-64k': ([infer(s, LONG, k) for s in GRID for k in ('transformer', 'ssa-block32')], 1800),
            'infer-400m-16h': ([infer('400m-16h', c, k) for c in (*CONTEXTS, LONG) for k in ('transformer', 'ssa-block32')], 1800)}


def test_each_config_runs_its_recorded_cells_and_settings():
    runs = recorded()
    assert set(CONFIGS) == {*runs, 'figure-400m', 'slice-gradient-check'}
    assert CONFIGS['slice-gradient-check']['entry'] == 'experiments/diagnostics/slice_gradient_check.py'
    for id, (cells, timeout) in runs.items():
        cfg = CONFIGS[id]
        assert cfg['id'] == id and cfg['entry'] == 'experiments/diagnostics/cost_grid.py' and 'python' not in cfg
        assert cfg['cells'] == cells and cfg['args'] == ['--timeout', str(timeout)]
        parsed = [cost_grid.parse(c) for c in cells]
        assert [p['id'] for p in parsed] == cells and len({p['mode'] for p in parsed}) == 1
    assert (cost_grid.SLICE, cost_grid.NEW, cost_grid.BLOCK) == (32, 256, {'transformer': None, 'ssa-one-pass': 0, 'ssa-block32': 32})
    figure = CONFIGS['figure-400m']
    assert figure['args'] == ['--train', 'train-grid,train-400m-64k,train-grid-64k', '--infer', 'infer-grid,infer-grid-64k']


def test_parse_refuses_unknown_shapes_and_kinds():
    assert cost_grid.parse('infer-fast-400m-16h-t2048-ssa-block32') == dict(
        id='infer-fast-400m-16h-t2048-ssa-block32', mode='infer', shape='400m-16h', context=2048, kind='ssa-block32')
    for bad in ('train-2b-t2048-full', 'train-3m-t2048-transformer', 'infer-fast-3m-t2048-hard', 'eval-3m-t2048-full'):
        with pytest.raises((AssertionError, AttributeError)): cost_grid.parse(bad)


@pytest.fixture
def tiny(monkeypatch):
    from needle_task import ssa_parallel
    monkeypatch.setattr(ssa_parallel, 'FLEX_ENABLED', ssa_parallel.FLEX_ENABLED)  # train_case switches it off for its process
    monkeypatch.setitem(cost_grid.SHAPES, 'tiny', (2, 64, 4, 128))
    monkeypatch.setattr(cost_grid, 'VOCAB', 512)
    return lambda mode, kind: dict(id=f'{mode}-tiny-{kind}', mode=mode, shape='tiny', context=1024, kind=kind)


@pytest.mark.parametrize('kind', ['full', 'hard', 'soft'])
def test_training_update_runs_with_rescoring_in_slices_of_32(tiny, monkeypatch, kind):
    import experiments.token_train as token_train
    real, used = token_train.checkpointed_batched_scorer, []

    def spy(*args, **options):
        used.append(options.get('max_batch_steps')); return real(*args, **options)
    monkeypatch.setattr(token_train, 'checkpointed_batched_scorer', spy)
    result = cost_grid.train_case(tiny('train', kind), 'cpu', warmup=1, steps=1)  # asserts reader (and scorer) gradients
    assert used == ([] if kind == 'full' else [32, 32])        # one re-scoring call per SSA update
    assert result['slice'] == (None if kind == 'full' else 32) and result.get('decisions') == (None if kind == 'full' else 29)
    assert result['mean_seconds'] > 0 and result['ms_per_1k_tokens'] == result['mean_seconds'] * 1e6 / 1024
    assert (result['scorer_parameters'] > 0) == (kind != 'full') and result['readable_tokens'] == 576
    assert token_train.checkpointed_batched_scorer is spy      # the cell put back what it found


@pytest.mark.parametrize('soft', [False, True])
def test_rescoring_slices_give_the_same_gradients(tiny, monkeypatch, soft):
    """The paper's claim for the slice of 32: same gradients as one pass over all decisions (float64, batch 2)."""
    import math
    import experiments.token_train as token_train
    from needle_task import ssa_parallel
    from needle_task.slm.models import make_model
    monkeypatch.setattr(ssa_parallel, 'FLEX_ENABLED', False)
    cfg = cost_grid.configs('tiny', 1024)[1]
    cfg['reader']['dropout'] = 0.
    torch.manual_seed(0); model = make_model(cfg).double()
    ids = torch.randint(1, 512, (2, 1024), generator=torch.Generator().manual_seed(1))
    phase = dict(ste_centered=True, sample_temp=1.) if not soft else dict(ste_centered=True, sample_temp=0., anneal=(.5, math.sqrt(.05), 0., 1., None, False))
    real = token_train.checkpointed_batched_scorer

    def gradients(size):
        monkeypatch.setattr(token_train, 'checkpointed_batched_scorer', lambda *a: real(*a, max_batch_steps=size))
        model.zero_grad(); torch.manual_seed(2)
        logits = model(ids, phase=phase, grad_checkpoint=True)
        torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 512), ids[:, 1:].reshape(-1)).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    one_pass = gradients(2048)
    assert one_pass.abs().sum() > 0
    for size in (64, 8, 2):
        assert ((gradients(size) - one_pass).norm() / one_pass.norm()).item() < 1e-12


@pytest.mark.parametrize('kind, decoder, block', [('transformer', 'FastTransformerDecoder', None),
                                                   ('ssa-one-pass', 'FastSSADecoder', 0), ('ssa-block32', 'FastSSADecoder', 32)])
def test_each_inference_kind_builds_its_decoder_and_generates(tiny, kind, decoder, block):
    result = cost_grid.infer_case(tiny('infer', kind), 'cpu', rows=1)
    assert (result['decoder'], result['block']) == (decoder, block) and len(result['rows']) == 1
    assert result['prompt_seconds'] > 0 and result['ms_per_generated_token'] > 0 and result['kv_state_mib'] > 0
    assert (result['scorer_parameters'] > 0) == (kind != 'transformer')
    if kind != 'transformer':                                     # 576 token slots per layer, whatever the context
        reader = result['config']['reader']
        assert result['kv_state_mib'] * 2 ** 20 == reader['n_layers'] * 2 * reader['d_model'] * 576 * 4


@pytest.mark.parametrize('id', ['train-grid', 'infer-grid'])
def test_suite_skips_finished_cells_and_records_failures(tmp_path, monkeypatch, id):
    launched, cells = [], [cost_grid.parse(c) for c in CONFIGS[id]['cells']]

    def fake_run(command, **options):
        if command[0] == 'git':
            return type('Done', (), dict(stdout='abc\n', returncode=0))()
        cell = json.loads(command[3]); launched.append(cell['id'])
        assert command[1] == cost_grid.__file__ and options['timeout'] == 7
        if cell['shape'] != '1b':                                 # '1b' cells die without writing a result
            cost_grid.write(command[4], dict(spec=cell, status='ok', ms_per_1k_tokens=1., prompt_seconds=1.))
        return type('Done', (), dict(returncode=1))()
    monkeypatch.setattr(cost_grid.subprocess, 'run', fake_run)
    cost_grid.suite(tmp_path, cells, 7)
    statuses = [json.loads(p.read_text())['status'] for p in tmp_path.glob('*.json')]
    assert launched == CONFIGS[id]['cells'] and statuses.count('ok') == 75 and statuses.count('failed') == 15
    launched.clear(); cost_grid.suite(tmp_path, cells, 7)
    summary = list(csv.reader((tmp_path/'summary.csv').open()))
    assert launched == [] and summary[0] == ['commit', *cost_grid.COLUMNS[cells[0]['mode']]]
    assert [row[1] for row in summary[1:]] == CONFIGS[id]['cells'] and summary[1][0] == 'abc'


def test_figure_reads_the_named_runs_and_writes_both_formats(tmp_path):
    pytest.importorskip('matplotlib')
    figure = importlib.util.spec_from_file_location('cost_figure', ROOT/'experiments/diagnostics/cost_figure.py')
    module = importlib.util.module_from_spec(figure); figure.loader.exec_module(module)
    for run, columns, values in (('t', cost_grid.COLUMNS['train'], dict(ms_per_1k_tokens=2., peak_allocated_gib=3.)),
                                 ('i', cost_grid.COLUMNS['infer'], dict(ms_per_generated_token=1., kv_state_mib=54.))):
        (tmp_path/run).mkdir()
        with (tmp_path/run/'summary.csv').open('w', newline='') as handle:
            table = csv.DictWriter(handle, ('commit', *columns)); table.writeheader()
            for cell in recorded()['train-grid' if run == 't' else 'infer-grid'][0]:
                table.writerow(dict(id=cell, status='oom' if cell.endswith('32768-soft') else 'ok', **values))
    module.main('t', 'i', tmp_path/'figure', '400m')
    assert all((tmp_path/'figure'/f'cost_scaling_400m.{s}').stat().st_size > 0 for s in ('pdf', 'png'))
