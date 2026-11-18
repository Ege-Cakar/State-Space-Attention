"""Bounded, isolated W&B publication of an already committed checkpoint journal.

Only rank zero owns Tracking. Call submit(history) AFTER saving that history in a
checkpoint, and progress() at training work boundaries (never from a timer).
Local journals survive upload failure; cloud availability never gates training.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from needle_task.slm.shared_locks import lock_path
import signal
import subprocess
import sys
import threading
import time
import uuid

import psutil


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path):
    return json.loads(path.read_text())


def _descendants(pid, owned):
    try:
        # Process objects retain creation time; kill() guards against PID reuse.
        owned.update(psutil.Process(pid).children(recursive=True))
    except (psutil.Error, OSError):
        pass
    return owned


def _kill_owned(owned):
    for process in owned:
        try:
            process.kill()
        except (psutil.Error, OSError):
            pass
    psutil.wait_procs(list(owned), timeout=1)


class Tracking:
    def __init__(self, output, config, run_id=None, *, history=(), init_timeout=60,
                 finish_timeout=30, stale_timeout=1800, retry_interval=60,
                 poll_interval=2, max_restarts=3):
        if min(init_timeout, finish_timeout, stale_timeout, retry_interval, poll_interval) <= 0:
            raise ValueError('Tracking timeouts must be positive')
        if not isinstance(max_restarts, int) or max_restarts < 0:
            raise ValueError('max_restarts must be a nonnegative integer')
        root = Path(output).resolve()/'tracking'
        root.mkdir(parents=True, exist_ok=True)
        identity = root/'identity.json'
        old = _read(identity) if identity.exists() else None
        destination = {k: config['wandb'].get(k) for k in ('project', 'entity')}
        destination['config_sha256'] = hashlib.sha256(json.dumps(config, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        if old and ((run_id is not None and run_id != old['run_id']) or
                    any(old.get(k) != v for k, v in destination.items())):
            raise ValueError('W&B identity differs from persistent run intent')
        self.run_id = old['run_id'] if old else run_id or uuid.uuid4().hex
        _atomic_json(identity, dict(run_id=self.run_id, **destination))
        # A surviving uploader must never consume a replacement allocation's
        # control signals or journal; only identity and the uploader lock are shared.
        self.directory = root/'allocations'/uuid.uuid4().hex
        self.directory.mkdir(parents=True)
        self.process, self.owner, self.closed, self.starts = None, None, False, 0
        self.last_start = float('-inf')
        self.finish_timeout, self.retry_interval = finish_timeout, retry_interval
        self.max_restarts = max_restarts
        self.history = deepcopy(list(history))
        _atomic_json(self.directory/'history.json', self.history)
        _atomic_json(self.directory/'spec.json', dict(config=config, run_id=self.run_id,
            parent_pid=os.getpid(), init_timeout=init_timeout, finish_timeout=finish_timeout,
            stale_timeout=stale_timeout, poll_interval=poll_interval, lock_path=str(root/'uploader.lock')))
        _atomic_json(root/'latest.json', dict(directory=str(self.directory), run_id=self.run_id))
        self.progress()

    def _start(self):
        self.starts += 1
        self.last_start = time.monotonic()
        try:
            with (self.directory/'uploader.log').open('ab') as stream:
                self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                    str(self.directory)], stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True)
                try:
                    self.owner = psutil.Process(self.process.pid)
                except psutil.NoSuchProcess:
                    self.owner = None
        except OSError as error:
            _atomic_json(self.directory/'status.json', dict(state='failed', error=str(error)))

    def progress(self):
        if self.closed:
            return
        (self.directory/'progress').touch()
        if (self.process is None or self.process.poll() is not None) and \
                self.starts <= self.max_restarts and time.monotonic()-self.last_start >= self.retry_interval:
            self._start()

    def submit(self, history):
        if self.closed:
            raise RuntimeError('Cannot submit to closed tracking')
        if list(history[:len(self.history)]) != self.history:
            raise ValueError('Committed tracking history must preserve its prefix')
        _atomic_json(self.directory/'history.json', history)
        self.history = deepcopy(list(history))
        self.progress()

    def close(self, *, completed=False, exit_code=75):
        if self.closed:
            return
        self.progress()
        self.closed = True
        _atomic_json(self.directory/'close.json', dict(completed=completed,
            exit_code=0 if completed else exit_code or 75))
        if self.process is not None:
            try:
                self.process.wait(timeout=self.finish_timeout + 2)
            except subprocess.TimeoutExpired:
                self._kill()
                _atomic_json(self.directory/'status.json', dict(state='failed', error='Uploader shutdown timed out'))

    def _kill(self):
        if self.owner is not None and self.owner.is_running():
            try:
                # Freeze before enumeration so the SDK cannot create another core.
                self.owner.suspend()
                _kill_owned(_descendants(self.owner.pid, set()))
                self.owner.kill()
            except psutil.Error:
                pass
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


def _upload(directory, stop, outcome, activity, *, sdk=None):
    """SDK calls stay in a daemon thread; the worker watchdog bounds every call."""
    spec = _read(directory/'spec.json')
    raw, failed = None, None

    def call(function, *args, timeout=None, **kwargs):
        activity['deadline'] = time.monotonic() + (timeout or spec['init_timeout'])
        try:
            return function(*args, **kwargs)
        finally:
            activity['deadline'] = None

    try:
        activity['deadline'] = time.monotonic() + spec['init_timeout']
        if sdk is None:
            import wandb as sdk
        settings = sdk.Settings(init_timeout=spec['init_timeout'],
            finish_timeout=spec['finish_timeout'], finish_timeout_raises=True,
            x_service_wait=spec['init_timeout'], heartbeat_seconds=30)
        raw = call(sdk.init, **spec['config']['wandb'], id=spec['run_id'], resume='allow',
                   config=spec['config'], settings=settings)
        call(raw.define_metric, 'step')
        call(raw.define_metric, '*', step_metric='step')
        call(raw.define_metric, 'live/step')
        call(raw.define_metric, 'live/*', step_metric='live/step')
        next_step = 0 if raw.settings.mode == 'offline' else int(raw.step)
        while True:
            # Observe stop BEFORE reading: close may arrive while an older
            # snapshot uploads, and its final checkpoint must also be drained.
            finishing = stop.is_set()
            history = _read(directory/'history.json')
            if not 0 <= next_step <= len(history):
                raise ValueError('W&B internal step is outside the committed checkpoint journal')
            while next_step < len(history):
                call(raw.log, history[next_step], step=next_step, commit=True)
                next_step += 1
            if finishing:
                break
            stop.wait(spec['poll_interval'])
    except Exception as error:
        failed = str(error)
        outcome.update(completed=False, exit_code=75)
    finally:
        if raw is not None:
            if not outcome['completed']:
                try:
                    call(raw.mark_preempting, timeout=spec['finish_timeout'])
                except Exception as error:
                    failed = failed or str(error)
            try:
                call(raw.finish, exit_code=0 if outcome['completed'] else outcome['exit_code'] or 75,
                     timeout=spec['finish_timeout'])
            except Exception as error:
                failed = failed or str(error)
        if sdk is not None:
            try:
                call(sdk.teardown, timeout=spec['finish_timeout'])
            except Exception as error:
                failed = failed or str(error)
        _atomic_json(directory/'status.json', dict(
            state='failed' if failed else 'completed' if outcome['completed'] else 'interrupted',
            error=failed, run_id=spec['run_id']))


def _parent_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _worker(directory):
    # Excludes a previous allocation's uploader while it finishes after parent exit.
    import fcntl
    spec = _read(directory/'spec.json')
    with lock_path(spec.get('lock_path', directory/'uploader.lock')).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _atomic_json(directory/'status.json', dict(state='waiting', run_id=spec['run_id'],
                error='Previous allocation uploader still holds the run lock'))
            return
        stop, outcome, activity = threading.Event(), dict(completed=False, exit_code=75), {}
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        thread = threading.Thread(target=_upload, args=(directory, stop, outcome, activity), daemon=True)
        thread.start()
        deadline, stamp, last_progress, owned = None, None, time.monotonic(), set()
        while thread.is_alive():
            _descendants(os.getpid(), owned)
            now = time.monotonic()
            if not stop.is_set():
                close = directory/'close.json'
                current_stamp = (directory/'progress').stat().st_mtime_ns
                if current_stamp != stamp:
                    stamp, last_progress = current_stamp, now
                stale = now-last_progress > spec['stale_timeout']
                call_deadline = activity.get('deadline')
                hung = call_deadline is not None and now >= call_deadline
                if close.exists() or stale or hung or not _parent_alive(spec['parent_pid']):
                    if close.exists() and not hung:
                        outcome.update(_read(close))
                    stop.set()
            if stop.is_set() and deadline is None:
                deadline = now + spec['finish_timeout']
            if deadline is not None and now >= deadline:
                _atomic_json(directory/'status.json', dict(state='failed', error='SDK call or shutdown timed out',
                                                           run_id=spec['run_id']))
                _kill_owned(_descendants(os.getpid(), owned))
                os.killpg(os.getpgrp(), signal.SIGKILL)
            thread.join(timeout=spec['poll_interval'])
        _kill_owned(_descendants(os.getpid(), owned))


if __name__ == '__main__':
    _worker(Path(sys.argv[1]))
    # SDK-created non-daemon threads cannot prolong an already bounded lifecycle.
    os._exit(0)
