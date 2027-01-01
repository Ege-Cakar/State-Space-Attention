"""Memory-mapped token data with explicit supervision and durable provenance."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .config import fingerprint


def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(root, rows, vocab_size, provenance, supervised):
    root = Path(root)
    if not 1 < vocab_size <= 2**32:
        raise ValueError('The corpus format requires vocabulary size 2..2**32')
    wide = vocab_size > 65536                # uint32 tokens, declared in the manifest; uint16 corpora are unchanged
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f'Output must be empty: {root}')
    files = ['tokens.bin', 'offsets.bin'] + (['labels.bin'] if supervised else [])
    from contextlib import ExitStack
    count = examples = 0
    with ExitStack() as stack:
        handles = {name: stack.enter_context((root / name).open('wb')) for name in files}
        np.array([0], dtype='<u8').tofile(handles['offsets.bin'])
        for row in rows:
            ids = np.asarray(row['input_ids'] if supervised else row)
            if ids.dtype.kind not in 'iu':
                raise ValueError('Token IDs must be integers')
            if ids.ndim != 1 or len(ids) < 1 or (ids < 0).any() or (ids >= vocab_size).any():
                raise ValueError('Invalid token sequence or token outside vocabulary')
            if supervised:
                labels = np.asarray(row['labels'])
                if labels.dtype.kind not in 'iu':
                    raise ValueError('Labels must be integers')
                if labels.shape != ids.shape or len(ids) < 2 or labels[0] != -100:
                    raise ValueError('Labels must align with input tokens; first label must be -100')
                valid = labels != -100
                if not valid.any() or (labels[valid] < 0).any() or (labels[valid] >= vocab_size).any():
                    raise ValueError('Invalid or empty supervised labels')
                labels.astype('<i4').tofile(handles['labels.bin'])
            ids.astype('<u4' if wide else '<u2').tofile(handles['tokens.bin'])
            count += len(ids); examples += 1
            np.array([count], dtype='<u8').tofile(handles['offsets.bin'])
        for f in handles.values():
            f.flush(); os.fsync(f.fileno())
    if not examples:
        raise ValueError('Cannot prepare an empty corpus')
    manifest = dict(version=1, kind='examples' if supervised else 'tokens', tokens=count,
                    examples=examples, vocab_size=vocab_size, provenance=provenance,
                    files={name: dict(bytes=(root/name).stat().st_size, sha256=file_hash(root/name))
                           for name in files})
    if wide:
        manifest['token_dtype'] = '<u4'
    atomic_json(root / 'manifest.json', manifest)
    return manifest


def write_corpus(root, documents, *, vocab_size, provenance):
    return _write(root, documents, vocab_size, provenance, False)


def write_examples(root, examples, *, vocab_size, provenance):
    return _write(root, examples, vocab_size, provenance, True)


class TokenCorpus:
    def __init__(self, root, verify=False):
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        if self.manifest['version'] != 1:
            raise ValueError('Unsupported corpus format')
        for name, info in self.manifest['files'].items():
            if name not in {'tokens.bin', 'offsets.bin', 'labels.bin', 'content_offsets.bin'}:
                raise ValueError('Unexpected corpus file')
            p = self.root / name
            if p.stat().st_size != info['bytes'] or (verify and file_hash(p) != info['sha256']):
                raise ValueError(f'Corpus size/hash mismatch: {name}')
        self.identity = fingerprint(self.manifest)
        if self.manifest.get('token_dtype', '<u2') not in ('<u2', '<u4'):
            raise ValueError('Unsupported token dtype')
        self.tokens = np.memmap(self.root / 'tokens.bin', mode='r', dtype=self.manifest.get('token_dtype', '<u2'))
        self.offsets = np.memmap(self.root / 'offsets.bin', mode='r', dtype='<u8')
        if len(self.tokens) != self.manifest['tokens'] or self.offsets[-1] != len(self.tokens):
            raise ValueError('Corpus length mismatch')
        if (len(self.offsets)!=self.manifest['examples']+1 or self.offsets[0]!=0
                or (self.offsets[1:]<=self.offsets[:-1]).any()):
            raise ValueError('Invalid document/example offsets')
        self.content_offsets = None
        if 'content_tokens' in self.manifest or 'content_offsets.bin' in self.manifest['files']:
            excluded = self.manifest['provenance'].get('content_token_excluded_ids')
            if ('content_offsets.bin' not in self.manifest['files'] or not isinstance(excluded, list)
                    or any(type(t) is not int or not 0 <= t < self.manifest['vocab_size'] for t in excluded)):
                raise ValueError('Content counts require explicit excluded token IDs and offsets')
            self.content_excluded_ids = excluded
            self.content_offsets = np.memmap(self.root/'content_offsets.bin', mode='r', dtype='<u8')
            if (len(self.content_offsets) != len(self.offsets) or self.content_offsets[0] != 0
                    or self.content_offsets[-1] != self.manifest.get('content_tokens')
                    or (self.content_offsets[1:] < self.content_offsets[:-1]).any()
                    or (np.diff(self.content_offsets) > np.diff(self.offsets)).any()):
                raise ValueError('Invalid content offsets')

    def content_count_at(self, input_offset):
        """Count content in the input prefix, scanning only its final document."""
        if self.content_offsets is None or not 0 <= input_offset <= len(self.tokens):
            raise ValueError('Content counting needs indexed content data and a valid input offset')
        doc = int(np.searchsorted(self.offsets, input_offset, side='right'))-1
        start = int(self.offsets[doc])
        return int(self.content_offsets[doc]) + int((~np.isin(
            self.tokens[start:input_offset], self.content_excluded_ids)).sum())

    def input_offset_at_content(self, count):
        """Exclusive position of the Nth content token; zero maps to input zero."""
        if self.content_offsets is None or not 0 <= count <= self.content_offsets[-1]:
            raise ValueError('Content position needs indexed content data and a valid count')
        if count == 0:
            return 0
        doc = int(np.searchsorted(self.content_offsets, count, side='left'))-1
        start, end = map(int, self.offsets[doc:doc+2])
        positions = np.flatnonzero(~np.isin(self.tokens[start:end], self.content_excluded_ids))
        return start + int(positions[count-int(self.content_offsets[doc])-1]) + 1

    def batch(self, offset, rows, context, count):
        if offset < 0 or rows < 1 or context < 2 or not 0 <= count <= rows * context:
            raise ValueError('Invalid corpus slice')
        if offset + count > len(self.tokens):
            raise ValueError('Corpus exhausted before the requested token budget')
        ids = torch.zeros(rows, context, dtype=torch.long)
        mask = torch.arange(rows * context).reshape(rows, context) < count
        ids[mask] = torch.from_numpy(np.array(self.tokens[offset:offset+count], dtype=np.int64))
        labels = ids.masked_fill(~mask, -100); labels[:, 0] = -100
        return ids, labels, mask


class ExampleCorpus(TokenCorpus):
    def __init__(self, root, verify=False):
        super().__init__(root, verify)
        if self.manifest['kind'] != 'examples':
            raise ValueError('Fine-tuning requires a supervised example corpus')
        self.labels = np.memmap(self.root / 'labels.bin', mode='r', dtype='<i4')
        if len(self.labels) != len(self.tokens):
            raise ValueError('Label/token length mismatch')

    def batch(self, offset, rows, context):
        if offset<0 or rows<1 or context<2:
            raise ValueError('Invalid example slice')
        ids = torch.zeros(rows, context, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for i in range(rows):
            row = (offset + i) % self.manifest['examples']
            a, b = map(int, self.offsets[row:row+2])
            if b - a > context:
                raise ValueError(f'Example {row} exceeds context; truncation is forbidden')
            ids[i, :b-a] = torch.from_numpy(np.array(self.tokens[a:b], dtype=np.int64))
            labels[i, :b-a] = torch.from_numpy(np.array(self.labels[a:b], dtype=np.int64))
            mask[i, :b-a] = True
        return ids, labels, mask
