"""Durable sequential evaluation records; the evaluator supplies the exact run identity."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import warnings

from .shared_locks import lock_path


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class EvaluationJournal:
    def __init__(self, path, identity, total):
        if type(total) is not int or total < 0:
            raise ValueError('total must be a nonnegative integer')
        self.path = Path(path).resolve()
        self.progress_path = Path(str(self.path) + '.progress.json')
        self.header = dict(version=1, identity=json.loads(_json(identity)), total=total)
        self.total = total
        self.records = []
        self._lock = self._stream = None
        self._hash = ''
        self._offset = 0
        self._failed = False

    def __enter__(self):
        if self._lock is not None:
            raise RuntimeError('Journal is already open')
        lock = lock_path(str(self.path) + '.lock')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = lock.open('a+b')
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.records = []
            self._hash, self._offset, self._failed = '', 0, False
            self._recover()
            self._stream = self.path.open('ab')
            if not self._offset:
                self._write(self.header)
                _sync_directory(self.path.parent)
            self._progress()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def _recover(self):
        snapshot = None
        if self.progress_path.exists():
            try:
                snapshot = json.loads(self.progress_path.read_bytes())
                assert snapshot['header'] == self.header
                assert type(snapshot['offset']) is int and snapshot['offset'] > 0
                assert type(snapshot['completed']) is int and 0 <= snapshot['completed'] <= self.total
                assert isinstance(snapshot['hash'], str)
            except (ValueError, KeyError, TypeError, AssertionError) as exc:
                raise ValueError('Invalid progress snapshot or identity mismatch') from exc
        snapshot_seen = snapshot is None
        tail = False
        if self.path.exists():
            with self.path.open('rb') as stream:
                for line in stream:
                    if not line.endswith(b'\n'):
                        tail = True
                        break
                    try:
                        envelope = json.loads(line)
                        payload = envelope['payload']
                        digest = hashlib.sha256(self._hash.encode() + _json(payload)).hexdigest()
                        if envelope['previous'] != self._hash or envelope['hash'] != digest:
                            raise ValueError('Journal checksum/hash chain mismatch')
                        if self._offset == 0:
                            if payload != self.header:
                                raise ValueError('Journal identity or total mismatch')
                        else:
                            self._validate_record(payload)
                            self.records.append(payload)
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f'Invalid journal record at byte {self._offset}: {exc}') from exc
                    self._hash = digest
                    self._offset += len(line)
                    if snapshot is not None and snapshot['offset'] == self._offset:
                        if snapshot['hash'] != digest or snapshot['completed'] != len(self.records):
                            raise ValueError('Progress snapshot disagrees with journal')
                        snapshot_seen = True
        if not snapshot_seen:
            raise ValueError('Journal lost or corrupted committed bytes from progress snapshot')
        if tail:
            warnings.warn(f'Discarding uncommitted partial journal tail at byte {self._offset}', RuntimeWarning)
            with self.path.open('r+b') as stream:
                stream.truncate(self._offset)
                stream.flush()
                os.fsync(stream.fileno())

    def _validate_record(self, record):
        if (not isinstance(record, dict) or type(record.get('index')) is not int
                or record['index'] != len(self.records) or len(self.records) >= self.total):
            raise ValueError('Journal records must have consecutive indices within total')

    def _write(self, payload):
        digest = hashlib.sha256(self._hash.encode() + _json(payload)).hexdigest()
        line = _json(dict(payload=payload, previous=self._hash, hash=digest)) + b'\n'
        try:
            self._stream.write(line)
            self._stream.flush()
            os.fsync(self._stream.fileno())
        except BaseException:
            self._failed = True
            raise
        self._hash = digest
        self._offset += len(line)

    def _progress(self):
        snapshot = dict(header=self.header, completed=len(self.records), total=self.total,
                        complete=len(self.records) == self.total, offset=self._offset,
                        hash=self._hash, updated_at=time.time())
        fd, temporary = tempfile.mkstemp(prefix=self.progress_path.name + '.', dir=self.path.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(_json(snapshot) + b'\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.progress_path)
            _sync_directory(self.path.parent)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def append(self, record):
        if self._stream is None or self._failed:
            raise RuntimeError('Journal must be open and healthy')
        record = json.loads(_json(record))
        self._validate_record(record)
        self._write(record)
        self.records.append(record)
        self._progress()

    def finalize(self):
        if self._stream is None or self._failed:
            raise RuntimeError('Journal must be open and healthy')
        if len(self.records) != self.total:
            raise ValueError('Cannot finalize an incomplete evaluation')
        self._progress()
