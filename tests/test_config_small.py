"""configs/small keeps each run definition it was verified with; the runner turns one into exact steps."""
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import experiments.config_small as config_small
from experiments.config_small import CONFIGS, LALTE, LALTE_LAYER, ROOT, ids, lalte_upstream, load, pack, plan, select

DIGEST_KEYS = ('entry', 'args', 'spec', 'backend', 'reader', 'seed', 'device', 'context_length', 'examples')
KEYS = {'id', 'gpu_gb', 'recorded_runtime', 'recorded_digest', *DIGEST_KEYS}
ENTRIES = {'experiments.token_train', 'experiments/token_train.py', 'needle_task.train', 'experiments.slm.thesis_train'}
# Content digests of fla/, configs/ and lte_utils.py (needle_task.slm.thesis_lalte.LALTE_SOURCES).
UPSTREAM = 'fd1bc8c19982dd150d5c9b865eac3bf63bae163c5585e72b7dca9e67d7c2fa91'
PATCHED = '6bf0b03ebeb151b7c161fd5ae556918e4a4997cc24fc817e7cd6ae939e50c039'
CONFIG = {i: load(i) for i in ids()}


def digest(cfg):
    body = {k: cfg[k] for k in DIGEST_KEYS if k in cfg}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def tokens(cfg):
    return cfg['spec']['benchmark_args'] if 'spec' in cfg else cfg['args']


def strings(value):
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (k, *strings(v))]
    if isinstance(value, list):
        return [s for v in value for s in strings(v)]
    return [value] if isinstance(value, str) else []


def test_every_line_keeps_its_verified_run_definition():
    assert len(CONFIG) == 1038 and sum('reader' in c for c in CONFIG.values()) == 9
    for path in CONFIGS.glob('*.jsonl'):
        for line in path.read_text().splitlines():
            cfg = json.loads(line)
            assert cfg['id'].split('/')[0] == path.stem and digest(cfg) == cfg['recorded_digest'], cfg['id']


def test_configs_hold_settings_only():
    for cid, cfg in CONFIG.items():
        if 'reader' in cfg:
            reader = CONFIG[cfg['reader']]
            assert reader['id'].split('/', 1)[1] == cid.split('/', 1)[1] and reader['entry'] == 'experiments.token_train'
            continue
        assert cfg['entry'] in ENTRIES and ('spec' in cfg) == (cfg['entry'] == 'experiments.slm.thesis_train')
        argv = tokens(cfg)
        assert not any(t.startswith(('--wandb', '--save-dir', '--resume', '--ckpt-every')) for t in argv), cid
        paths = [argv[i + 1] for i, t in enumerate(argv) if t == '--text-path']
        assert all(p in ('{data_dir}/tinystories/TinyStories-train.txt', '{data_dir}/wikitext-103/wt103.txt') for p in paths)
        model = cfg.get('spec', {}).get('model', {})
        assert (cfg.get('backend', '').startswith('lalte')) == (model.get('kind') == 'lalte'), cid
        if 'source_root' in model:
            assert model['source_root'] == ('{hola_root}' if cfg['backend'] == 'hola' else '{lalte_root}')
        assert (cfg.get('backend') == 'lalte-patched') == cid.startswith('suite_3m_lalte_patched/')


def test_every_small_scale_csv_run_has_a_config():
    """Each small/* config results/paper_results.csv cites exists; each config is cited or is a cited re-score's reader."""
    with open(ROOT / 'results/paper_results.csv') as f:
        cited = {c for r in csv.DictReader(f) for c in r['config'].split(' minus ') if c}
    small = {c.split('/', 1)[1] for c in cited if c.startswith('small/')}
    assert small <= set(CONFIG)
    assert set(CONFIG) == small | {CONFIG[c]['reader'] for c in small if 'reader' in CONFIG[c]}


def test_configs_name_no_paths_accounts_or_logging_destinations():
    # Paths enter only as placeholders and W&B/output flags never, so no machine, user or W&B name can.
    for cid, cfg in CONFIG.items():
        assert set(cfg) <= KEYS and all(re.fullmatch(r'[a-z0-9_]+/[A-Za-z0-9_.-]+', i) for i in (cid, cfg.get('reader', cid)))
        for s in strings({k: v for k, v in cfg.items() if k not in ('id', 'reader', 'entry')}):
            assert ('/' not in s or s.startswith('{data_dir}/')) and not re.search(r'[@~\\]|://', s), (cid, s)
    readme = (CONFIGS / 'README.md').read_text()
    assert not re.search(r'(^|[\s(`"\'])[/~]|@|://', readme, re.M)
    assert {p.name for p in CONFIGS.iterdir() if p.is_file()} == {'README.md', *(f"{i.split('/')[0]}.jsonl" for i in CONFIG)}


def test_upstream_lalte_is_the_vendored_copy_with_the_patch_reversed(tmp_path):
    from needle_task.slm.thesis_lalte import LALTE_SOURCES, source_identity
    assert source_identity(LALTE) == LALTE_SOURCES[PATCHED]
    row = next(i for i, c in CONFIG.items() if c.get('backend') == 'lalte-upstream')
    build, train = plan(row, data_dir=tmp_path, output_dir=tmp_path)
    subprocess.run(build['argv'], cwd=build['cwd'], env={**os.environ, **build['env']}, check=True)
    dest = Path(train['env']['PYTHONPATH'].split(os.pathsep)[0])
    assert source_identity(dest) == LALTE_SOURCES[UPSTREAM] and lalte_upstream(dest) == dest
    files = lambda root: {p.relative_to(root) for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    assert files(LALTE) - files(dest) == {Path('PATCH.md')} and files(dest) <= files(LALTE)
    changed = [p for p in files(dest) if (dest / p).read_bytes() != (LALTE / p).read_bytes()]
    assert [str(p) for p in changed] == [LALTE_LAYER]
    old, new = (LALTE / LALTE_LAYER).read_text().splitlines(), (dest / LALTE_LAYER).read_text().splitlines()
    assert [(a.strip(), b.strip()) for a, b in zip(old, new) if a != b] == [(
        "mode = self.mode if self.training else ('fused_recurrent' if q_len <= 64 else self.mode)",
        "mode = 'fused_recurrent' if q_len <= 64 else self.mode")] and len(old) == len(new)


CASES = {
    'token_train': lambda c: c['entry'] == 'experiments.token_train',
    'token_train script': lambda c: c['entry'] == 'experiments/token_train.py',
    'needle_task.train': lambda c: c['entry'] == 'needle_task.train' and '--text-path' in c['args'],
    'thesis_train': lambda c: 'spec' in c and 'backend' not in c and '--text-path' in tokens(c),
    'thesis_train hola': lambda c: c.get('backend') == 'hola' and 'source_root' in c['spec']['model'],
    'thesis_train lalte-upstream': lambda c: c.get('backend') == 'lalte-upstream',
    'thesis_train lalte-patched': lambda c: c.get('backend') == 'lalte-patched',
}


@pytest.mark.parametrize('case', CASES)
def test_dry_run_plan(case, tmp_path):
    cfg = next(c for c in CONFIG.values() if 'reader' not in c and CASES[case](c))
    data, out, hola = (tmp_path / d for d in ('data', 'out', 'hola'))
    cid, name, run = cfg['id'], cfg['id'].split('/', 1)[1], (tmp_path / 'out' / cfg['id']).resolve()
    *pre, step = plan(cid, data_dir=data, output_dir=out, hola_root=hola)
    fill = lambda t: t.replace('{data_dir}', str(data.resolve()))
    tail = ['--wandb', '--wandb-mode', 'offline', '--wandb-name', name, '--save-dir', str(run)]
    assert step['cwd'] == str(ROOT) and step['env']['WANDB_DIR'] == str(run)
    root = {'hola': hola.resolve(), 'lalte-patched': LALTE, 'lalte-upstream': out.resolve() / '_backends/lalte-upstream'}
    assert step['env'].get('PYTHONPATH', '').split(':')[0] == str(root.get(cfg.get('backend'), ''))
    assert [s['argv'][3:] for s in pre] == ([['lalte-upstream', str(root['lalte-upstream'])]]
                                           if cfg.get('backend') == 'lalte-upstream' else [])
    if 'spec' in cfg:
        assert step['argv'] == [sys.executable, '-m', cfg['entry'], '--spec', str(run / 'spec.json')]
        spec = json.loads(step['writes'][str(run / 'spec.json')])
        assert spec['benchmark_args'] == [*map(fill, tokens(cfg)), *tail]
        body = lambda s: {**s, 'benchmark_args': None, 'model': {**s['model'], 'source_root': None}}
        assert body(spec) == body(cfg['spec'])
        if 'source_root' in cfg['spec']['model']:
            assert spec['model']['source_root'] == step['env']['PYTHONPATH'].split(':')[0]
        from needle_task.train import parse_args
        argv = spec['benchmark_args']
    else:
        launch = [cfg['entry']] if cfg['entry'].endswith('.py') else ['-m', cfg['entry']]
        argv = step['argv'][1 + len(launch):]
        assert step['argv'][:1 + len(launch)] == [sys.executable, *launch] and argv == [*map(fill, cfg['args']), *tail]
        assert step['writes'] == {}
        if 'token_train' in cfg['entry']:
            from experiments.token_train import parse_args
        else:
            from needle_task.train import parse_args
    args = parse_args(argv)
    assert (args.save_dir, args.wandb, args.wandb_name, args.wandb_mode) == (str(run), True, name, 'offline')
    assert args.text_path in ('', fill('{data_dir}/tinystories/TinyStories-train.txt'), fill('{data_dir}/wikitext-103/wt103.txt'))


def test_dry_run_plan_cued_rescore(tmp_path):
    cid, cfg = next((i, c) for i, c in CONFIG.items() if 'reader' in c)
    name, out = cid.split('/', 1)[1], tmp_path.resolve() / 'out'
    step, = plan(cid, data_dir=tmp_path, output_dir=out)
    assert step['argv'] == [sys.executable, '-m', 'experiments.config_small', 'cued-eval',
                            '--checkpoint', str(out / cfg['reader'] / f'{name}.pt'), '--seed', str(cfg['seed']),
                            '--device', 'cuda', '--context-length', '3072', '--examples', '128',
                            '--output', str(out / cid / f'{name}.json')]


def test_runtime_options_and_refusals(tmp_path):
    hola_row = next(i for i, c in CONFIG.items() if c.get('backend') == 'hola')
    with pytest.raises(ValueError, match='hola_root'):
        plan(hola_row, data_dir=tmp_path, output_dir=tmp_path)
    with pytest.raises(ValueError, match='wandb_mode'):
        plan(hola_row, data_dir=tmp_path, output_dir=tmp_path, hola_root=tmp_path, wandb_mode='disabled')
    row = next(i for i, c in CONFIG.items() if c['entry'] == 'experiments.token_train')
    argv = plan(row, data_dir=tmp_path, output_dir=tmp_path, wandb_mode='online', wandb_project='P',
                wandb_entity='E', device='cpu')[-1]['argv']
    from experiments.token_train import parse_args
    args = parse_args(argv[3:])
    assert (args.device, args.wandb_mode, args.wandb_project, args.wandb_entity) == ('cpu', 'online', 'P', 'E')


def test_execute_writes_files_then_runs_steps_in_order(tmp_path):
    log, spec = tmp_path / 'log', tmp_path / 'run' / 'spec.json'
    write = f'import os; open({str(log)!r}, "a").write(os.environ["STEP"] + str(os.path.exists({str(spec)!r})))'
    step = lambda name, writes: dict(argv=[sys.executable, '-c', write], env={'STEP': name}, cwd=str(tmp_path), writes=writes)
    code = f"from experiments.config_small import execute; execute({[step('a', {}), step('b', {str(spec): '{}'})]!r})"
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)
    assert log.read_text() == 'aFalsebTrue' and spec.read_text() == '{}'


def test_execute_forwards_a_stop_to_the_trainer_and_exits_with_its_code(tmp_path):
    ready, got = tmp_path / 'ready', tmp_path / 'got'
    trainer = (f'import pathlib, signal, sys, time\n'
               f'signal.signal(signal.SIGUSR1, lambda *a: (open({str(got)!r}, "a").write("usr1 "), sys.exit(75)))\n'
               f'pathlib.Path({str(ready)!r}).touch()\n'
               f'time.sleep(60)')
    step = dict(argv=[sys.executable, '-c', trainer], env={}, cwd=str(tmp_path), writes={})
    runner = subprocess.Popen([sys.executable, '-c', f'from experiments.config_small import execute; execute([{step!r}])'], cwd=ROOT)
    for _ in range(200):
        if ready.exists(): break
        time.sleep(0.05)
    runner.send_signal(signal.SIGUSR1)  # the runner alone, as a scheduler signals the launched process
    assert runner.wait(timeout=30) == 75 and got.read_text() == 'usr1 '


def test_a_trainer_that_misses_the_signal_still_stops_through_its_stop_file(tmp_path):
    ready, stop = tmp_path / 'ready', tmp_path / 'stop'
    stop.write_text('SIGUSR1\n')  # left by an earlier stop: must not stop the new run
    trainer = (f'import os, pathlib, signal, sys, time\n'
               f'signal.signal(signal.SIGUSR1, signal.SIG_IGN)\n'
               f'assert not os.path.exists(os.environ["SSA_STOP_FILE"])\n'
               f'pathlib.Path({str(ready)!r}).touch()\n'
               f'while not os.path.exists(os.environ["SSA_STOP_FILE"]): time.sleep(0.05)\n'
               f'sys.exit(75)')
    step = dict(argv=[sys.executable, '-c', trainer], env={'SSA_STOP_FILE': str(stop)}, cwd=str(tmp_path), writes={})
    runner = subprocess.Popen([sys.executable, '-c', f'from experiments.config_small import execute; execute([{step!r}])'], cwd=ROOT)
    for _ in range(200):
        if ready.exists(): break
        time.sleep(0.05)
    runner.send_signal(signal.SIGUSR1)
    assert runner.wait(timeout=30) == 75 and stop.read_text() == 'SIGUSR1\n'


def test_a_signal_to_the_runner_group_spares_the_trainer_helpers(tmp_path):
    """timeout and Slurm signal a whole process group; a trainer's helper processes (torch.compile workers) die of
    SIGUSR1, so the trainer runs in its own session and only the runner forwards the stop to it."""
    ready, got = tmp_path / 'ready', tmp_path / 'got'
    trainer = (f'import pathlib, signal, subprocess, sys, time\n'
               f'helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
               f'def stop(*a):\n'
               f'    time.sleep(0.5)\n'
               f'    open({str(got)!r}, "w").write("alive" if helper.poll() is None else "dead"); helper.kill(); sys.exit(75)\n'
               f'signal.signal(signal.SIGUSR1, stop)\n'
               f'pathlib.Path({str(ready)!r}).touch()\n'
               f'time.sleep(60)')
    step = dict(argv=[sys.executable, '-c', trainer], env={}, cwd=str(tmp_path), writes={})
    runner = subprocess.Popen([sys.executable, '-c', f'from experiments.config_small import execute; execute([{step!r}])'],
                              cwd=ROOT, start_new_session=True)
    for _ in range(200):
        if ready.exists(): break
        time.sleep(0.05)
    os.killpg(runner.pid, signal.SIGUSR1)  # the runner's whole group, as timeout and Slurm signal it
    assert runner.wait(timeout=30) == 75 and got.read_text() == 'alive'


def test_every_trainer_step_names_a_stop_file_in_its_run_directory(tmp_path):
    for cid in (next(i for i, c in CONFIG.items() if c['entry'] == e)
                for e in ('needle_task.train', 'experiments.token_train', 'experiments.slm.thesis_train')):
        step = plan(cid, data_dir=tmp_path, output_dir=tmp_path, hola_root=tmp_path)[-1]
        assert step['env']['SSA_STOP_FILE'] == str(tmp_path.resolve() / cid / 'stop')


def test_cli_dry_run_prints_the_plan(tmp_path):
    cid = next(i for i, c in CONFIG.items() if c['entry'] == 'needle_task.train')
    out = subprocess.run([sys.executable, 'experiments/config_small.py', 'run', cid, '--data-dir', str(tmp_path),
                          '--output-dir', str(tmp_path), '--dry-run'], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == plan(cid, data_dir=tmp_path, output_dir=tmp_path)


def test_every_config_has_a_gpu_estimate():
    for cid, cfg in CONFIG.items():
        assert type(cfg['gpu_gb']) in (int, float) and cfg['gpu_gb'] > 0, cid
        assert 'reader' not in cfg or cfg['gpu_gb'] == CONFIG[cfg['reader']]['gpu_gb'], cid


def test_select_by_prefix_or_file(tmp_path):
    assert select('suite_3m/cued3072__fifo__L__lr1e-4') == [f'suite_3m/cued3072__fifo__L__lr1e-4__s{s}' for s in range(3)]
    listed = tmp_path / 'ids.txt'
    listed.write_text('cued_rescore/cued3072__fifo__L__lr1e-4__s0\n\n20m/khopfull100__gdn__XXL__lr1e-4__s1\n'
                      'cued_rescore/cued3072__fifo__L__lr1e-4__s0\n')
    assert select(str(listed)) == ['cued_rescore/cued3072__fifo__L__lr1e-4__s0', '20m/khopfull100__gdn__XXL__lr1e-4__s1']
    for bad in ('no_such_suite/', str(tmp_path / 'missing.txt')):
        with pytest.raises(ValueError):
            select(bad)
    listed.write_text('suite_3m/not_a_run\n')
    with pytest.raises(ValueError, match='unknown'):
        select(str(listed))


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Fake configs and processes: a run exits 0 after `polls` polls and writes its finished marker, exits 1 when
    `fail`, raises SIGUSR1 in this process at its first poll when `signal`, and exits 75 once it is signalled."""
    cfgs, events, alive = {}, [], []
    def add(cid, gb, polls=2, **flags):
        cfgs[cid] = dict(id=cid, gpu_gb=gb, polls=polls, **flags)
    def fake_plan(cid, *, output_dir, **options):
        name = cid.split('/', 1)[1]
        marker = Path(output_dir) / cid / (f'{name}.json' if 'reader' in cfgs[cid] else f'{name}.done')
        helper = [dict(argv=['helper'], env={}, cwd=str(tmp_path), writes={})] if cfgs[cid].get('helper') else []
        return helper + [dict(argv=[cid, str(marker)], env={}, cwd=str(tmp_path),
                              writes={str(marker.parent / 'spec.json'): '{}'})]
    class Process:
        def __init__(self, argv, env, cwd, stdout, stderr, start_new_session):
            assert start_new_session  # a run hears of a stop only from the pack
            self.argv, self.device, self.signals = argv, env['CUDA_VISIBLE_DEVICES'], []
            if argv == ['helper']:
                events.append(('helper', self.device))
                return
            self.cfg, self.polls = cfgs[argv[0]], cfgs[argv[0]]['polls']
            alive.append(self)
            assert Path(argv[1]).parent.joinpath('spec.json').read_text() == '{}'  # writes come first
            events.append(('start', argv[0], self.device, sum(cfgs[p.argv[0]]['gpu_gb'] for p in alive
                                                              if p.device == self.device)))
        def wait(self):
            return 0
        def send_signal(self, signum):
            self.signals.append(signum)
        def poll(self):
            self.polls -= 1
            if self.cfg.get('signal') and not self.signals:
                os.kill(os.getpid(), signal.SIGUSR1)  # the pack forwards it to every running process
            rc = 75 if self.signals else None if self.polls > 0 else 1 if self.cfg.get('fail') else 0
            if rc == 0:
                Path(self.argv[1]).write_text('')
            if rc is not None:
                alive.remove(self)
                events.append(('end', self.argv[0], rc))
            return rc
    monkeypatch.setattr(config_small, '_configs', lambda: cfgs)
    monkeypatch.setattr(config_small, 'plan', fake_plan)
    run = lambda chosen, **kw: pack(chosen, **{'budget_gb': 10, 'devices': ['0', '1'], 'output_dir': tmp_path,
                                               'data_dir': tmp_path, 'poll': 0, 'popen': Process, **kw})
    return add, run, events


def test_pack_fills_each_device_within_budget_largest_first(fake, tmp_path, capsys):
    add, run, events = fake
    sizes = {'a/small': 2, 'a/big': 8, 'a/mid': 5, 'a/over': 12, 'a/mid2': 5, 'a/tiny': 1}
    for cid, gb in sizes.items():
        add(cid, gb, polls=3)
    assert run(list(sizes)) == 0
    starts = [e for e in events if e[0] == 'start']
    assert [e[1] for e in starts][:2] == ['a/over', 'a/big']  # largest first; over budget runs alone on an idle device
    assert all(total <= 10 or (cid == 'a/over' and total == 12) for _, cid, _, total in starts)
    assert {e[2] for e in starts} == {'0', '1'} and len(starts) == 6
    assert all((tmp_path / cid / f"{cid.split('/')[1]}.log").exists() for _, cid, *_ in starts)
    out = capsys.readouterr().out
    assert sum(line.startswith('start ') for line in out.splitlines()) == 6 and out.count('finish ') == 6
    assert 'pack: 6 finished, 0 failed, 0 stopped, 0 skipped, 0 not started' in out


def test_pack_skips_finished_runs_and_reports_failures(fake, tmp_path, capsys):
    add, run, events = fake
    add('a/done', 4)
    add('a/bad', 4, fail=True)
    (tmp_path / 'a/done').mkdir(parents=True)
    (tmp_path / 'a/done/done.done').write_text('')
    assert run(['a/done', 'a/bad']) == 1
    assert [e[1] for e in events if e[0] == 'start'] == ['a/bad']
    out = capsys.readouterr().out
    assert 'finished a/done' in out and 'fail a/bad (exit 1' in out


def test_pack_runs_a_rescore_after_its_reader(fake, tmp_path):
    add, run, events = fake
    add('t/r', 6, polls=4)
    add('t/other', 3)
    add('s/r', 6, reader='t/r')
    add('s/orphan', 6, reader='t/absent')
    add('t/absent', 6)
    assert run(['s/r', 't/other', 't/r']) == 0
    assert events.index(('end', 't/r', 0)) < events.index(next(e for e in events if e[:2] == ('start', 's/r')))
    events.clear()
    assert run(['s/orphan']) == 1 and events == []  # reader neither selected nor finished: skipped
    (tmp_path / 't/absent').mkdir()
    (tmp_path / 't/absent/absent.done').write_text('')
    assert run(['s/orphan']) == 0 and [e[1] for e in events if e[0] == 'start'] == ['s/orphan']


def test_pack_forwards_signals_and_stops_starting(fake, capsys):
    add, run, events = fake
    add('a/one', 4, polls=5, signal=True)
    add('a/two', 4, polls=5)
    add('a/three', 4, polls=5)
    handler = signal.getsignal(signal.SIGUSR1)
    assert run(['a/one', 'a/two', 'a/three'], devices=['0']) == 75
    assert [e for e in events if e[0] == 'end'] == [('end', 'a/one', 75), ('end', 'a/two', 75)]
    assert signal.getsignal(signal.SIGUSR1) == handler
    assert '1 not started' in capsys.readouterr().out


def test_pack_runs_helper_steps_once_on_the_run_device(fake):
    add, run, events = fake
    add('a/x', 6, helper=True)
    add('a/y', 6, helper=True)
    assert run(['a/x', 'a/y']) == 0
    assert [e for e in events if e[0] == 'helper'] == [('helper', '0')]


def test_pack_dry_run_lists_the_queue(tmp_path, capsys):
    chosen = ['cued_rescore/cued3072__fifo__L__lr1e-4__s0', 'suite_3m/cued3072__fifo__L__lr1e-4__s0',
              'cued_rescore/cued3072__fifo__L__lr1e-4__s1']
    def refuse(*args, **kwargs):
        raise AssertionError('dry run started a process')
    assert pack(chosen, budget_gb=20, devices=['0'], output_dir=tmp_path, data_dir=tmp_path, dry_run=True, popen=refuse) == 0
    assert capsys.readouterr().out.splitlines() == [  # equal estimates keep the given order
        'would run cued_rescore/cued3072__fifo__L__lr1e-4__s0 (6 GB) after suite_3m/cued3072__fifo__L__lr1e-4__s0',
        'would run suite_3m/cued3072__fifo__L__lr1e-4__s0 (6 GB)',
        'skip cued_rescore/cued3072__fifo__L__lr1e-4__s1: reader not selected and not finished',
        '2 to run, 1 to skip, on devices 0 with 20 GB each']
