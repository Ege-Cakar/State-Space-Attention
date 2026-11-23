"""Configs of the window-size probe (diagnostics/window-size/...) on the post-trained SSA: its learned memory slots
converted to window chunks, and its reader with the scorer bypassed and memory kept by a content-blind rule. Each
config is one recorded probe run, its command carries that run's settings, and both scripts run end to end on a tiny
checkpoint."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
sys.path.insert(0, str(ROOT))
import config_400m as C  # noqa: E402
from experiments.diagnostics import fixed_window, window_conversion  # noqa: E402

TRAIN = 'posttrain/khop/ssa-trainable/extra880'
LEARNED = 'diagnostics/window-size/learned-memory'
SWEEPS = ['budget-r36', 'budget-r72', 'budget-r144', 'budget-r288', 'context-2k', 'context-8k', 'context-16k', 'context-32k']
TASKS = {f'diagnostics/window-size/{rule}-memory/{sweep}': (rule, task)  # config -> (memory rule, recorded array task)
         for rule in ('random', 'reservoir') for task, sweep in enumerate(SWEEPS)}
BUDGETS, WINDOWS, CONTEXTS = (36, 72, 144, 288), (1, 5, 9, 13, 17, 25, 35, 71), (2048, 8192, 16384, 32768)


def recorded_layouts(rule, task):
    """(context, [(label, M, w, rule)]) of one array task, as the recorded probes built it."""
    if task < len(BUDGETS):
        R = BUDGETS[task]
        rows = [(f'w{w}-{rule}', R - w - 1, w, rule) for w in WINDOWS if R - w - 1 >= 1]
        if rule == 'random':  # the sliding-window and full-attention references ran with random memory only
            rows += [('sliding', R - 2, 1, 'recency')] + ([('full-attention', 8192//16 - 2, 1, 'recency')] if task == 0 else [])
        return 8192, rows
    return CONTEXTS[task - len(BUDGETS)], [(f'w13-{rule}', 22, 13, rule), (f'w1-{rule}', 34, 1, rule)] + (
        [('sliding', 34, 1, 'recency')] if rule == 'random' else [])


def _parsed(script, id):
    return script.parse(C.load(id)['args'] + ['--checkpoint', 'CK', '--corpus', 'D', '--output', 'O'])


def test_configs_and_commands(tmp_path):
    ours = sorted(i for i in C.ids() if i.startswith('diagnostics/window-size/'))
    assert ours == sorted([LEARNED, *TASKS])
    D, O = (tmp_path/'D').resolve(), (tmp_path/'O').resolve()
    for id in ours:
        c = C.load(id)
        assert c == dict(id=id, kind='diagnostic', checkpoints={'checkpoint': TRAIN}, data={'corpus': '@data:language-test'},
                         entry=f'experiments/diagnostics/{"window_conversion" if id == LEARNED else "fixed_window"}.py',
                         args=c['args'], outputs=['summary.json'])
        (step,) = C.plan(id, data_dir=D, output_dir=O)
        assert step['argv'][1:] == [str(ROOT/c['entry']), '--checkpoint', str(C._checkpoint(TRAIN, O)),
                                    '--corpus', str(D/'language-test'), *c['args'], '--output', str(O/id)]
        assert C.deps(id) == [('data/language-test', 'done'), (TRAIN, 'done')]


def test_learned_memory_is_the_recorded_conversion_probe():
    a = _parsed(window_conversion, LEARNED)
    assert (a.contexts, a.cap, a.device) == ([2048, 8192], 2032, 'cuda')
    assert window_conversion.LAYOUT == (34, 16, 1, 0, 0., True)


@pytest.mark.parametrize('id', TASKS)
def test_fixed_window_layouts_are_the_recorded_ones(id):
    a = _parsed(fixed_window, id)
    assert (a.context, fixed_window.layouts(a, 16), a.cap, a.seed, a.device) == (*recorded_layouts(*TASKS[id]), 2032, 0, 'cuda')
    assert fixed_window.LAYOUT == (16, 0, 'original')


# ---- the scripts, end to end on a tiny checkpoint (CPU) ----

@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    """A tiny trained SSA (M = 2 memory chunks, C = 2, w = 1) and a held-out corpus of 120 tokens."""
    from needle_task.slm.data import write_corpus
    from needle_task.slm.train import train
    from test_slm_train import run_config, ssa_policy
    root = tmp_path_factory.mktemp('tiny')
    write_corpus(root/'data', [list(range(32))*16], vocab_size=32, provenance={})
    write_corpus(root/'test', [[(7*i+j) % 31+1 for j in range(40)] for i in range(3)], vocab_size=32, provenance={})
    cfg = run_config(root, 'ssa')
    cfg.update(context=16, total_tokens=250, global_batch_tokens=64, ssa_training=ssa_policy())
    train(cfg, root/'ssa', device='cpu')
    return root


@pytest.fixture(scope='module')
def converted(tiny, tmp_path_factory):
    """(argv, summary) of the conversion script at 8 and 16 tokens, capped at 3 chunks (6 tokens)."""
    out = tmp_path_factory.mktemp('converted')
    argv = ['--checkpoint', str(tiny/'ssa/latest.pt'), '--corpus', str(tiny/'test'), '--contexts', '8', '16',
            '--cap', '6', '--device', 'cpu', '--output', str(out)]
    with pytest.MonkeyPatch.context() as m:
        m.setattr(window_conversion, 'LAYOUT', (2, 2, 1, 0, 0., True))
        window_conversion.main(argv)
    return argv, json.loads((out/'summary.json').read_text())


def test_window_conversion_script(tiny, converted, monkeypatch):
    from needle_task.slm.data import TokenCorpus
    from needle_task.slm.evaluate import heldout_nll, load_checkpoint_model
    argv, s = converted
    model, _ = load_checkpoint_model(tiny/'ssa/latest.pt')
    for c in ('8', '16'):
        r = s['results'][c]
        assert len(r['uncapped']) == len(r['capped']) == 3 and r['path_control_relative_nll_difference'] < 1e-5
        native = heldout_nll(model, TokenCorpus(tiny/'test'), batch_rows=1, context=int(c), device='cpu')
        assert r['targets'] == native['targets'] and r['learned']['nll'] == pytest.approx(native['nll'], rel=1e-5)
        assert r['mean_learned_residents_read'][-1] == 0                 # k = M reads no learned resident
        assert r['capped'][-1]['nll'] == pytest.approx(r['uncapped'][-1]['nll'], rel=1e-5)   # the cap spans its window
    for capped, uncapped in zip(s['results']['8']['capped'], s['results']['8']['uncapped']):  # the cap cannot bind at 8
        assert capped['nll'] == pytest.approx(uncapped['nll'], rel=1e-5)
    monkeypatch.setattr(window_conversion, 'LAYOUT', (2, 2, 1, 0, 0., True))
    window_conversion.main(argv)                                         # a rerun only reads the saved progress
    assert json.loads((Path(argv[-1])/'summary.json').read_text()) == s
    with pytest.raises(ValueError, match='layout'):
        monkeypatch.setattr(window_conversion, 'LAYOUT', (34, 16, 1, 0, 0., True)); window_conversion.main(argv)


def test_fixed_window_script(tiny, converted, tmp_path, monkeypatch):
    monkeypatch.setattr(fixed_window, 'LAYOUT', (2, 0, 'original'))

    def run(out, *extra):
        fixed_window.main(['--checkpoint', str(tiny/'ssa/latest.pt'), '--corpus', str(tiny/'test'), '--context', '16',
                           '--budget', '4', '--windows', '1', '2', '--cap', '6', '--seed', '0', '--device', 'cpu',
                           '--output', str(tmp_path/out), *extra])
        return json.loads((tmp_path/out/'summary.json').read_text())
    s = run('random', '--rule', 'random', '--sliding', '--full-attention')
    r = s['results']
    assert {k: (v['memory_chunks'], v['window_chunks'], v['rule']) for k, v in r.items()} == {
        'w1-random': (2, 1, 'random'), 'w2-random': (1, 2, 'random'), 'sliding': (2, 1, 'recency'),
        'full-attention': (6, 1, 'recency')}
    assert s['targets'] == converted[1]['results']['16']['targets'] and (s['budget'], s['seed']) == (4, 0)
    # the sliding window is the conversion probe's k = M read (the table's no-memory row), and the cap spans it
    for cap in ('uncapped', 'capped'):
        assert r['sliding'][cap]['nll'] == pytest.approx(converted[1]['results']['16'][cap][-1]['nll'], rel=1e-5)
    # a memory that never fills (8 chunks: M = 7 and 6 against at most 6 and 5 eligible) is full attention
    never = run('reservoir', '--rule', 'reservoir', '--budget', '9', '--windows', '1', '2')['results']
    for row in ('w1-reservoir', 'w2-reservoir'):
        for cap in ('uncapped', 'capped'):
            assert never[row][cap]['nll'] == pytest.approx(r['full-attention'][cap]['nll'], rel=1e-5)
    assert run('random', '--rule', 'random', '--sliding', '--full-attention') == s   # a rerun only reads the saved progress
    with pytest.raises(ValueError, match='memory chunk'):
        run('bad', '--rule', 'random', '--windows', '3')
