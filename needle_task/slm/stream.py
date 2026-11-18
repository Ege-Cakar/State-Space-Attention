"""Prepare an exact content-token budget from an immutable Hugging Face revision."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import re

import numpy as np

from .config import fingerprint
from .data import atomic_json, file_hash, TokenCorpus


def prepare_stream(output, spec, *, rows=None, tokenizer=None, resume=False, batch_documents=256, stop_check=None):
    required = {'dataset','dataset_revision','split','tokenizer','tokenizer_revision','text_field',
                'add_bos_token','add_eos_token','total_content_tokens','skip_documents',
                'shuffle_buffer','seed'}
    if set(spec)!=required or any(v is None for v in spec.values()):
        raise ValueError(f'Explicit stream settings required: {sorted(required)}')
    for key in ('dataset_revision','tokenizer_revision'):
        if not re.fullmatch('[0-9a-f]{40}',spec[key]):
            raise ValueError(f'{key} must be an immutable full commit revision')
    if (type(spec['total_content_tokens']) is not int or spec['total_content_tokens']<1
            or spec['skip_documents']<0
            or spec['shuffle_buffer']<0 or any(type(spec[key]) is not bool for key in ('add_bos_token','add_eos_token'))):
        raise ValueError('Invalid stream budget/order settings')
    if batch_documents < 1:
        raise ValueError('batch_documents must be positive')
    root = Path(output); root.mkdir(parents=True, exist_ok=True)
    identity = fingerprint(spec)
    state_file = root/'preparation.json'
    if state_file.exists():
        if not resume:
            raise FileExistsError('Existing preparation requires --resume')
        state = json.loads(state_file.read_text())
        if state['identity'] != identity:
            raise ValueError('Preparation identity mismatch')
        if not {'tokens','content_tokens','documents','last_document_truncated'} <= state.keys():
            raise ValueError('Preparation state lacks content-token accounting')
        if (root/'manifest.json').exists():
            return TokenCorpus(root, verify=True).manifest
    else:
        leftovers = {path.name for path in root.iterdir()}
        allowed = {'preparation.json.tmp','tokens.bin','offsets.bin','content_offsets.bin'}
        if leftovers and not (resume and leftovers <= allowed):
            raise FileExistsError(f'Output must be empty: {root}')
        state = dict(identity=identity, tokens=0, content_tokens=0, documents=0,
                     last_document_truncated=False)
        atomic_json(state_file, state)
    if state['tokens'] == state['content_tokens'] == state['documents'] == 0:
        (root/'tokens.bin').touch()
        for name in ('offsets.bin','content_offsets.bin'):
            np.array([0], dtype='<u8').tofile(root/name)
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(spec['tokenizer'],revision=spec['tokenizer_revision'])
    if type(tokenizer.vocab_size) is not int or not 1 < tokenizer.vocab_size <= 65536:
        raise ValueError('Tokenizer vocabulary must fit uint16')
    special_ids, excluded_ids = {}, []
    for name in ('bos', 'eos'):
        token_id = getattr(tokenizer, name+'_token_id', None)
        if type(token_id) is not int or not 0 <= token_id < tokenizer.vocab_size:
            raise ValueError(f'Invalid {name} token ID for tokenizer vocabulary')
        if token_id not in excluded_ids:
            excluded_ids.append(token_id)
        special_ids[name] = [token_id] if spec['add_'+name+'_token'] else []
    if rows is None:
        from datasets import load_dataset
        rows=load_dataset(spec['dataset'],revision=spec['dataset_revision'],split=spec['split'],streaming=True)
    if spec['shuffle_buffer']:
        rows=rows.shuffle(seed=spec['seed'],buffer_size=spec['shuffle_buffer'])
    # Replay the immutable seeded stream before skipping committed documents. HF
    # shuffle iterator snapshots do not preserve their buffer across restarts.
    rows = iter(rows)
    with (root/'tokens.bin').open('r+b') as tokens, (root/'offsets.bin').open('r+b') as offsets, \
            (root/'content_offsets.bin').open('r+b') as content_offsets:
        if (os.fstat(tokens.fileno()).st_size < 2*state['tokens']
                or os.fstat(offsets.fileno()).st_size < 8*(state['documents']+1)
                or os.fstat(content_offsets.fileno()).st_size < 8*(state['documents']+1)):
            raise ValueError('Committed preparation data is missing or truncated')
        tokens.truncate(2*state['tokens']); tokens.seek(0, 2)
        offsets.truncate(8*(state['documents']+1)); offsets.seek(0, 2)
        content_offsets.truncate(8*(state['documents']+1)); content_offsets.seek(0, 2)
        replay = (spec['skip_documents']+state['documents']
                  if state['content_tokens'] < spec['total_content_tokens'] else 0)
        while replay:
            batch = list(islice(rows, min(replay, batch_documents)))
            if not batch:
                raise ValueError('Source exhausted while replaying committed documents')
            replay -= len(batch)
            (root/'progress').touch()
            if stop_check is not None and stop_check():
                raise SystemExit(75)
        while state['content_tokens'] < spec['total_content_tokens']:
            batch = list(islice(rows, batch_documents))
            if not batch:
                raise ValueError('Source exhausted before the requested content-token budget')
            texts = [row[spec['text_field']] for row in batch]
            if any(not isinstance(text, str) for text in texts):
                raise ValueError('Source text field must be a string')
            sequences = (tokenizer(texts, add_special_tokens=False)['input_ids']
                         if callable(tokenizer) else
                         [tokenizer.encode(text, add_special_tokens=False) for text in texts])
            if len(sequences) != len(texts):
                raise ValueError('Tokenizer returned the wrong number of documents')
            for sequence in sequences:
                ids = np.asarray(sequence)
                if ids.ndim != 1 or (len(ids) and (ids.dtype.kind not in 'iu' or (ids<0).any() or (ids>=tokenizer.vocab_size).any())):
                    raise ValueError('Invalid tokenized source document')
                body = ids.astype('<u2')
                content = ~np.isin(body, excluded_ids)
                remaining = spec['total_content_tokens']-state['content_tokens']
                body_content = int(content.sum())
                truncated = body_content > remaining
                if truncated:
                    body = body[:np.flatnonzero(content)[remaining-1]+1]
                    body_content = remaining
                actual = np.concatenate([np.asarray(special_ids['bos'], dtype='<u2'), body,
                                         np.asarray(special_ids['eos'], dtype='<u2')])
                if not len(actual):
                    raise ValueError('Empty tokenized source document')
                actual.tofile(tokens)
                state['tokens'] += len(actual)
                state['content_tokens'] += body_content
                state['documents'] += 1
                state['last_document_truncated'] = truncated
                np.array([state['tokens']], dtype='<u8').tofile(offsets)
                np.array([state['content_tokens']], dtype='<u8').tofile(content_offsets)
                if state['content_tokens'] == spec['total_content_tokens']:
                    break
            for stream in (tokens, offsets, content_offsets):
                stream.flush(); os.fsync(stream.fileno())
            atomic_json(state_file, state)
            (root/'progress').touch()
            print(json.dumps({key: state[key] for key in ('tokens','content_tokens','documents')}),
                  flush=True)
            if (stop_check is not None and stop_check()
                    and state['content_tokens'] < spec['total_content_tokens']):
                raise SystemExit(75)
    provenance = dict(format='hf-stream', **spec, content_token_excluded_ids=excluded_ids,
                      last_document_truncated=state['last_document_truncated'],
                      source_documents_skipped=spec['skip_documents'],
                      source_documents_emitted=state['documents'],
                      source_documents_consumed=spec['skip_documents']+state['documents'])
    manifest = dict(version=1, kind='tokens', tokens=state['tokens'],
                    content_tokens=state['content_tokens'], examples=state['documents'],
                    vocab_size=tokenizer.vocab_size, provenance=provenance,
                    files={name: dict(bytes=(root/name).stat().st_size, sha256=file_hash(root/name))
                           for name in ('tokens.bin','offsets.bin','content_offsets.bin')})
    atomic_json(root/'manifest.json', manifest)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--spec')
    for key in ('dataset','dataset_revision','split','tokenizer','tokenizer_revision','text_field'):
        p.add_argument('--'+key.replace('_','-'))
    for key in ('total_content_tokens','skip_documents','shuffle_buffer','seed'):
        p.add_argument('--'+key.replace('_','-'),type=int)
    for key in ('bos', 'eos'):
        p.add_argument('--add-'+key+'-token',action=argparse.BooleanOptionalAction)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--batch-documents', type=int, default=256)
    args=vars(p.parse_args()); output=args.pop('output')
    resume=args.pop('resume'); batch_documents=args.pop('batch_documents')
    spec=args.pop('spec')
    if spec:
        if any(value is not None for value in args.values()):
            p.error('Use a spec file or individual stream settings, not both')
        args=json.loads(Path(spec).read_text())
    from ..resume import install_stop_handlers, stop_requested
    install_stop_handlers()
    prepare_stream(output,args,resume=resume,batch_documents=batch_documents,stop_check=stop_requested)


if __name__=='__main__':
    main()
