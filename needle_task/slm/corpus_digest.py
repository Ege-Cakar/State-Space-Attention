"""Path-independent content digest of a prepared corpus directory (standard library only).

A corpus is manifest.json (metadata: its provenance records source paths) plus content files:
tokens.bin, offsets.bin, labels.bin, content_offsets.bin and records.jsonl. The digest covers the
content files' bytes and the manifest's counts, never provenance, so a regenerated copy and the
original agree wherever they live. Run: python corpus_digest.py DIR [DIR ...] [--manifest-only]
"""
import hashlib
import json
from pathlib import Path
import sys

COUNTS = ('version', 'kind', 'tokens', 'examples', 'vocab_size', 'content_tokens')


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''): digest.update(block)
    return digest.hexdigest()


def content_digest(root, *, verify=True):
    """sha256 of the canonical JSON of counts and per-file {bytes, sha256}; verify rehashes every file."""
    root = Path(root); manifest = json.loads((root/'manifest.json').read_text())
    files = dict(manifest['files'])
    if 'records' in manifest: files[manifest['records']['path']] = manifest['records']
    content = {k: manifest[k] for k in COUNTS if k in manifest}
    content['files'] = {name: dict(bytes=info['bytes'], sha256=info['sha256']) for name, info in files.items()}
    if verify:
        for name, info in content['files'].items():
            path = root/name
            if path.stat().st_size != info['bytes'] or _sha256(path) != info['sha256']:
                raise ValueError(f'{path} differs from its manifest')
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


if __name__ == '__main__':
    paths = [a for a in sys.argv[1:] if a != '--manifest-only']
    for path in paths: print(content_digest(path, verify='--manifest-only' not in sys.argv[1:]), path)
