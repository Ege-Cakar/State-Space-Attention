"""Tracking tests use a fake SDK and never contact W&B."""
import json
import os
import threading
from types import SimpleNamespace

import pytest

from needle_task.slm import tracking


class FakeRun:
    def __init__(self, step=0, mode='online'):
        self.step, self.settings = step, SimpleNamespace(mode=mode)
        self.rows, self.metrics, self.finishes = [], [], []
        self.preempted = False

    def log(self, row, *, step, commit):
        self.rows.append((step, row, commit)); self.step = step + 1

    def define_metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))

    def mark_preempting(self):
        self.preempted = True

    def finish(self, *, exit_code):
        self.finishes.append(exit_code)


class FakeSDK:
    Settings = staticmethod(lambda **kw: kw)

    def __init__(self, run):
        self.run = run
        self.torn_down = False

    def init(self, **kwargs):
        self.kwargs = kwargs
        return self.run

    def teardown(self):
        self.torn_down = True


def setup_upload(tmp_path, rows, *, completed=True):
    tracking._atomic_json(tmp_path/'spec.json', dict(config={'wandb': {'project': 'test', 'mode': 'online'}},
        run_id='stable', parent_pid=1, init_timeout=2, finish_timeout=1, stale_timeout=5, poll_interval=.01))
    tracking._atomic_json(tmp_path/'history.json', rows)
    stop = threading.Event(); stop.set()
    return stop, {'completed': completed, 'exit_code': 0 if completed else 75}, {}


def test_replay_uses_internal_index_and_keeps_training_axis(tmp_path):
    rows = [{'step': 100, 'nll': 4.}, {'step': 200, 'nll': 3.}, {'step': 300, 'nll': 2.}]
    stop, outcome, activity = setup_upload(tmp_path, rows)
    sdk = FakeSDK(FakeRun(step=1))
    tracking._upload(tmp_path, stop, outcome, activity, sdk=sdk)
    assert sdk.run.rows == [(1, rows[1], True), (2, rows[2], True)]
    assert sdk.kwargs['id'] == 'stable' and sdk.kwargs['resume'] == 'allow'
    assert (('*',), {'step_metric': 'step'}) in sdk.run.metrics
    assert sdk.run.finishes == [0] and not sdk.run.preempted
    assert sdk.torn_down


def test_interruption_preempts_and_finishes_nonzero(tmp_path):
    args = setup_upload(tmp_path, [], completed=False)
    sdk = FakeSDK(FakeRun())
    tracking._upload(tmp_path, *args, sdk=sdk)
    assert sdk.run.preempted and sdk.run.finishes == [75]


def test_cloud_ahead_is_rejected_without_publishing(tmp_path):
    args = setup_upload(tmp_path, [{'step': 1}])
    sdk = FakeSDK(FakeRun(step=2))
    tracking._upload(tmp_path, *args, sdk=sdk)
    status = json.loads((tmp_path/'status.json').read_text())
    assert status['state'] == 'failed' and 'checkpoint' in status['error']
    assert not sdk.run.rows and sdk.run.finishes == [75]


def test_offline_replays_full_committed_history(tmp_path):
    args = setup_upload(tmp_path, [{'step': 20}, {'step': 40}])
    sdk = FakeSDK(FakeRun(step=1, mode='offline'))
    tracking._upload(tmp_path, *args, sdk=sdk)
    assert [v[0] for v in sdk.run.rows] == [0, 1]


def test_intent_survives_failure_before_first_checkpoint(tmp_path, monkeypatch):
    launches = []
    monkeypatch.setattr(tracking.Tracking, '_start', lambda self: launches.append(self.run_id))
    cfg = {'wandb': {'project': 'test', 'mode': 'online'}}
    a = tracking.Tracking(tmp_path, cfg)
    b = tracking.Tracking(tmp_path, cfg)
    assert a.run_id == b.run_id == launches[0]
    assert json.loads((tmp_path/'tracking'/'identity.json').read_text())['run_id'] == a.run_id
    with pytest.raises(ValueError, match='identity'):
        tracking.Tracking(tmp_path, cfg, run_id='different')


def test_submit_preserves_committed_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking.Tracking, '_start', lambda self: None)
    run = tracking.Tracking(tmp_path, {'wandb': {'project': 'test'}}, history=[{'step': 5}])
    run.submit([{'step': 5}, {'step': 10}])
    with pytest.raises(ValueError, match='prefix'):
        run.submit([{'step': 6}])
    assert json.loads((run.directory/'history.json').read_text()) == [{'step': 5}, {'step': 10}]


def test_submit_does_not_alias_callers_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking.Tracking, '_start', lambda self: None)
    history = [{'step': 5}]
    run = tracking.Tracking(tmp_path, {'wandb': {'project': 'test'}}, history=history)
    history[0]['step'] = 6
    with pytest.raises(ValueError, match='prefix'):
        run.submit(history)


@pytest.fixture
def fake_sdk_process(tmp_path, monkeypatch):
    root = tmp_path/'sdk'; root.mkdir()
    trace = root/'trace.jsonl'
    (root/'wandb.py').write_text('''
import json, os, subprocess, sys, threading
from types import SimpleNamespace

def event(kind, **values):
    with open(os.environ['FAKE_TRACE'], 'a') as f:
        f.write(json.dumps(dict(kind=kind, **values)) + '\\n')

def Settings(**kwargs):
    return kwargs

class Run:
    step = 0
    settings = SimpleNamespace(mode='online')
    def define_metric(self, *args, **kwargs): pass
    def log(self, row, **kwargs): event('log', row=row, **kwargs)
    def mark_preempting(self): event('preempt')
    def finish(self, **kwargs):
        event('finish', **kwargs)
        if os.environ.get('FAKE_HANG') == 'finish': threading.Event().wait()

def init(**kwargs):
    event('init', id=kwargs['id'])
    if os.environ.get('FAKE_DETACH'):
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        event('child', pid=child.pid)
    if os.environ.get('FAKE_HANG') == 'init': threading.Event().wait()
    return Run()

def teardown():
    if os.environ.get('FAKE_HANG') == 'teardown': threading.Event().wait()
''')
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join((str(root), os.environ.get('PYTHONPATH', ''))))
    monkeypatch.setenv('FAKE_TRACE', str(trace))
    return trace


def wait_until(predicate, timeout=5):
    import time
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError('Uploader did not reach expected state before deadline')


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_stale_input_preempts_and_new_work_restarts_same_id(tmp_path, fake_sdk_process):
    run = tracking.Tracking(tmp_path/'run', {'wandb': {'project': 'test'}}, history=[{'step': 5}],
        init_timeout=2, finish_timeout=1, stale_timeout=.2, retry_interval=.01, poll_interval=.01)
    try:
        wait_until(lambda: run.process.poll() is not None)
        first = events(fake_sdk_process)
        assert [e['kind'] for e in first] == ['init', 'log', 'preempt', 'finish']
        assert first[-1]['exit_code'] == 75
        run.progress()
        wait_until(lambda: len([e for e in events(fake_sdk_process) if e['kind']=='init']) == 2)
        run.close(completed=True)
        trace = events(fake_sdk_process)
        assert len({e['id'] for e in trace if e['kind']=='init'}) == 1
        assert trace[-1] == {'kind': 'finish', 'exit_code': 0}
    finally:
        run._kill()


@pytest.mark.parametrize('hang', ['init', 'finish', 'teardown'])
def test_hung_sdk_is_killed_without_hanging_parent(tmp_path, fake_sdk_process, monkeypatch, hang):
    monkeypatch.setenv('FAKE_HANG', hang)
    run = tracking.Tracking(tmp_path/'run', {'wandb': {'project': 'test'}}, init_timeout=.1,
        finish_timeout=.1, stale_timeout=5, retry_interval=10, poll_interval=.01)
    try:
        wait_until(lambda: any(e['kind']=='init' for e in events(fake_sdk_process)))
        if hang != 'init':
            run.close(completed=True)
        wait_until(lambda: run.process.poll() is not None)
        assert _status(run)['state'] == 'failed'
    finally:
        run._kill()


def _status(run):
    return json.loads((run.directory/'status.json').read_text())


def test_restart_limit_is_per_allocation(tmp_path, monkeypatch):
    launches = []
    def launch(self):
        launches.append(self.run_id)
        self.starts += 1
        self.last_start = tracking.time.monotonic()
        self.process = SimpleNamespace(poll=lambda: 1)
    monkeypatch.setattr(tracking.Tracking, '_start', launch)
    run = tracking.Tracking(tmp_path, {'wandb': {'project': 'test'}}, max_restarts=3)
    for _ in range(20):
        run.last_start = float('-inf')
        run.progress()
    assert len(launches) == 4


def test_parent_exit_marks_interrupted(tmp_path, fake_sdk_process):
    import os
    import subprocess
    import sys
    directory = tmp_path/'orphan'; directory.mkdir()
    setup_upload(directory, [])
    spec = tracking._read(directory/'spec.json')
    # A reaped child PID is a concrete exited parent, without guessing a PID.
    gone = subprocess.Popen([sys.executable, '-c', 'pass']); gone.wait()
    spec['parent_pid'] = gone.pid
    tracking._atomic_json(directory/'spec.json', spec)
    (directory/'progress').touch()
    process = subprocess.Popen([sys.executable, tracking.__file__, str(directory)], start_new_session=True)
    try:
        process.wait(timeout=5)
        trace = events(fake_sdk_process)
        assert trace[-2:] == [{'kind': 'preempt'}, {'kind': 'finish', 'exit_code': 75}]
        assert tracking._read(directory/'status.json')['state'] == 'interrupted'
    finally:
        try:
            os.killpg(process.pid, tracking.signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=1)


def test_sigterm_requests_preemption(tmp_path, fake_sdk_process):
    import signal
    run = tracking.Tracking(tmp_path/'run', {'wandb': {'project': 'test'}},
        init_timeout=2, finish_timeout=1, stale_timeout=5, poll_interval=.01)
    try:
        wait_until(lambda: any(e['kind']=='init' for e in events(fake_sdk_process)))
        run.process.send_signal(signal.SIGTERM)
        run.process.wait(timeout=5)
        assert events(fake_sdk_process)[-2:] == [{'kind': 'preempt'}, {'kind': 'finish', 'exit_code': 75}]
    finally:
        run._kill()


def test_close_drains_journal_committed_during_previous_publication(tmp_path):
    rows = [{'step': 100, 'nll': 4.}, {'step': 200, 'nll': 3.}]
    stop, outcome, activity = setup_upload(tmp_path, rows[:1])
    stop.clear()
    sdk = FakeSDK(FakeRun())
    original = sdk.run.log

    def log(row, **kwargs):
        original(row, **kwargs)
        if kwargs['step'] == 0:
            # The parent commits the final checkpoint and closes while the SDK
            # is still publishing an older journal snapshot.
            tracking._atomic_json(tmp_path/'history.json', rows)
            stop.set()

    sdk.run.log = log
    tracking._upload(tmp_path, stop, outcome, activity, sdk=sdk)
    assert sdk.run.rows == [(0, rows[0], True), (1, rows[1], True)]
    assert sdk.run.finishes == [0]


def test_allocations_have_independent_control_and_share_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking.Tracking, '_start', lambda self: None)
    cfg = {'wandb': {'project': 'test'}}
    old = tracking.Tracking(tmp_path, cfg, history=[{'step': 10}])
    old_spec = tracking._read(old.directory/'spec.json')
    new = tracking.Tracking(tmp_path, cfg, history=[{'step': 10}, {'step': 20}])
    new.close(completed=True)
    assert old.directory != new.directory
    assert old.run_id == new.run_id
    assert tracking._read(old.directory/'history.json') == [{'step': 10}]
    assert tracking._read(old.directory/'spec.json') == old_spec
    assert not (old.directory/'close.json').exists()
    assert tracking._read(new.directory/'close.json')['completed']
    assert old_spec['lock_path'] == tracking._read(new.directory/'spec.json')['lock_path']
    latest = tracking._read(tmp_path/'tracking'/'latest.json')
    assert latest['directory'] == str(new.directory)


def test_precheckpoint_identity_rejects_changed_config(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking.Tracking, '_start', lambda self: None)
    cfg = {'wandb': {'project': 'test'}, 'seed': 7}
    tracking.Tracking(tmp_path, cfg)
    with pytest.raises(ValueError, match='identity'):
        tracking.Tracking(tmp_path, {**cfg, 'seed': 8})


def test_finish_timeout_is_reported_as_failure(tmp_path):
    args = setup_upload(tmp_path, [])
    sdk = FakeSDK(FakeRun())

    def finish(**kwargs):
        assert sdk.kwargs['settings']['finish_timeout_raises'] is True
        raise TimeoutError('Fake SDK flush timed out')

    sdk.run.finish = finish
    tracking._upload(tmp_path, *args, sdk=sdk)
    status = tracking._read(tmp_path/'status.json')
    assert status['state'] == 'failed' and status['error'] == 'Fake SDK flush timed out'


def test_overlapping_uploader_cannot_consume_new_allocation_close(tmp_path, fake_sdk_process):
    cfg = {'wandb': {'project': 'test'}}
    old = tracking.Tracking(tmp_path/'run', cfg, init_timeout=2, finish_timeout=1,
                            stale_timeout=5, retry_interval=60, poll_interval=.01)
    new = None
    try:
        wait_until(lambda: any(e['kind']=='init' for e in events(fake_sdk_process)))
        new = tracking.Tracking(tmp_path/'run', cfg, init_timeout=2, finish_timeout=1,
                                stale_timeout=5, retry_interval=60, poll_interval=.01)
        wait_until(lambda: new.process.poll() is not None)
        new.close(completed=True)
        assert old.process.poll() is None
        old.close(completed=False)
        trace = events(fake_sdk_process)
        assert len([e for e in trace if e['kind']=='init']) == 1
        assert trace[-2:] == [{'kind': 'preempt'}, {'kind': 'finish', 'exit_code': 75}]
    finally:
        old._kill()
        if new is not None:
            new._kill()


@pytest.mark.parametrize('shutdown', ['watchdog', 'parent', 'completed'])
def test_detached_service_is_killed(tmp_path, fake_sdk_process, monkeypatch, shutdown):
    import psutil
    monkeypatch.setenv('FAKE_DETACH', '1')
    if shutdown != 'completed':
        monkeypatch.setenv('FAKE_HANG', 'init')
    run = tracking.Tracking(tmp_path/'run', {'wandb': {'project': 'test'}},
        init_timeout=.2 if shutdown == 'watchdog' else 5,
        finish_timeout=.1, stale_timeout=5, retry_interval=10, poll_interval=.01)
    child = None
    try:
        wait_until(lambda: any(e['kind']=='child' for e in events(fake_sdk_process)))
        child = psutil.Process(next(e['pid'] for e in events(fake_sdk_process) if e['kind']=='child'))
        assert os.getpgid(child.pid) != os.getpgid(run.process.pid)
        if shutdown == 'parent':
            run._kill()
        elif shutdown == 'completed':
            run.close(completed=True)
        wait_until(lambda: run.process.poll() is not None)
        wait_until(lambda: not child.is_running())
        if shutdown != 'parent':
            assert _status(run)['state'] == ('completed' if shutdown == 'completed' else 'failed')
    finally:
        run._kill()
        if child is not None and child.is_running():
            child.kill()
