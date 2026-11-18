import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def journal_type():
    try:
        module = importlib.import_module('needle_task.slm.eval_journal')
    except ModuleNotFoundError:
        pytest.fail('Resumable evaluation journal is not implemented')
    return module.EvaluationJournal


def record(index):
    return dict(index=index, prediction=f'answer {index}', reference='reference', query='query')


def test_interruption_resume_preserves_predictions(tmp_path):
    path = tmp_path / 'eval.jsonl'
    Journal = journal_type()
    with pytest.raises(InterruptedError):
        with Journal(path, {'checkpoint': 'abc'}, 2) as journal:
            journal.append(record(0))
            raise InterruptedError
    prefix = path.read_bytes()
    with Journal(path, {'checkpoint': 'abc'}, 2) as journal:
        assert journal.records == [record(0)]
        journal.append(record(1))
        journal.finalize()
    assert path.read_bytes().startswith(prefix)
    progress = json.loads(Path(str(path) + '.progress.json').read_text())
    assert progress['completed'] == 2
    assert progress['complete'] is True
    assert progress['updated_at']


@pytest.mark.parametrize('identity,total', [({'checkpoint': 'def'}, 2), ({'checkpoint': 'abc'}, 3)])
def test_identity_mismatch_rejects_without_writing(tmp_path, identity, total):
    path = tmp_path / 'eval.jsonl'
    Journal = journal_type()
    with Journal(path, {'checkpoint': 'abc'}, 2) as journal:
        journal.append(record(0))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        with Journal(path, identity, total):
            pass
    assert path.read_bytes() == before


def test_partial_uncommitted_tail_and_stale_progress(tmp_path):
    path = tmp_path / 'eval.jsonl'
    Journal = journal_type()
    with Journal(path, {}, 3) as journal:
        journal.append(record(0))
        stale = journal.progress_path.read_bytes()
        journal.append(record(1))
    committed = path.read_bytes()
    Path(str(path) + '.progress.json').write_bytes(stale)
    with path.open('ab') as stream:
        stream.write(b'{"interrupted":')
    with pytest.warns(RuntimeWarning, match='uncommitted partial'), Journal(path, {}, 3) as journal:
        assert journal.records == [record(0), record(1)]
        assert path.read_bytes() == committed
        assert json.loads(journal.progress_path.read_text())['completed'] == 2


@pytest.mark.parametrize('damage', ['middle', 'committed_tail', 'complete_garbage'])
def test_corruption_rejected_without_repair(tmp_path, damage):
    path = tmp_path / 'eval.jsonl'
    Journal = journal_type()
    with Journal(path, {}, 3) as journal:
        journal.append(record(0))
        journal.append(record(1))
    data = path.read_bytes()
    data = (data.replace(b'answer 0', b'ANSWER 0') if damage == 'middle' else
            data[:-7] if damage == 'committed_tail' else data + b'bad line\n')
    path.write_bytes(data)
    with pytest.raises(ValueError):
        with Journal(path, {}, 3):
            pass
    assert path.read_bytes() == data


def test_indices_concurrency_and_completion_guard(tmp_path):
    path = tmp_path / 'eval.jsonl'
    Journal = journal_type()
    with Journal(path, {}, 2) as journal:
        with pytest.raises((RuntimeError, BlockingIOError)):
            with Journal(path, {}, 2):
                pass
        with pytest.raises(ValueError):
            journal.append(record(1))
        with pytest.raises(ValueError):
            journal.finalize()
        journal.append(record(0))
        with pytest.raises(ValueError):
            journal.append(record(0))
        journal.append(record(1))
        with pytest.raises(ValueError):
            journal.append(record(2))


def test_process_killed_after_commit_resumes(tmp_path):
    import os
    import subprocess
    path = tmp_path / 'eval.jsonl'
    script = """
import sys, time
from needle_task.slm.eval_journal import EvaluationJournal
with EvaluationJournal(sys.argv[1], {'checkpoint': 'abc'}, 2) as journal:
    journal.append(dict(index=0, prediction='answer 0', reference='reference', query='query'))
    print('committed', flush=True)
    time.sleep(30)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    child = subprocess.Popen([sys.executable, '-c', script, str(path)], stdout=subprocess.PIPE, env=env, cwd=tmp_path)
    try:
        assert child.stdout.readline() == b'committed\n'
        child.kill()
        child.wait(timeout=5)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    with journal_type()(path, {'checkpoint': 'abc'}, 2) as journal:
        assert journal.records == [record(0)]
        journal.append(record(1))


def test_configured_shared_lock_is_used(tmp_path, monkeypatch):
    import fcntl
    from needle_task.slm.shared_locks import lock_path
    shared = tmp_path / 'shared'
    shared.mkdir()
    monkeypatch.setenv('SSA_SHARED_LOCK_ROOT', str(shared))
    path = tmp_path / 'eval.jsonl'
    with journal_type()(path, {}, 1):
        with lock_path(str(path) + '.lock').open('a+b') as contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not Path(str(path) + '.lock').exists()
