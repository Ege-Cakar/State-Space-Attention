"""Re-encode a pinned k-hop corpus, preserving semantic examples and row order."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .symbol_encoding import TOKENIZER, encode_row, decode_ids, validate_mapping


def convert(source, output, proof, *, expected_identity, tokenizer):
    from needle_task.slm.data import ExampleCorpus, fingerprint
    from needle_task.slm.mix import _records
    from needle_task.slm.posttrain import _splits, _tokenizer
    from needle_task.slm.prepare import _token_row, _write_supervised

    output = Path(output)
    if output.exists():raise FileExistsError(output)
    mapping = validate_mapping(proof)
    old = ExampleCorpus(source, verify=True)
    if old.identity != expected_identity:raise ValueError('Source corpus identity differs')
    if _tokenizer(old.manifest['provenance']) != (TOKENIZER['name'], TOKENIZER['revision']):
        raise ValueError('Original embedding vocabulary differs')
    splits = _splits(old)
    if len(splits) != 1 or not splits <= {'train', 'validation', 'test'}:
        raise ValueError('An explicit, unmixed source split is required')
    records = _records(old)
    semantic = hashlib.sha256()
    counts, old_lengths, new_lengths = Counter(), [], []
    provenance = dict(format='supervised-jsonl', split=next(iter(splits)),
        tokenizer=dict(name='atomic-khop-existing-vocabulary', revision=fingerprint(mapping), vocab_size=32000),
        encoding_contract='native-id-identity-v1', embedding_tokenizer=TOKENIZER,
        symbol_ids=mapping, source=dict(path=str(Path(source).resolve()), identity=old.identity),
        policy=dict(one_existing_token_per_symbol=True, order='unchanged', special_tokens=False))

    def rows():
        for i, row in enumerate(records):
            a, b = map(int, old.offsets[i:i+2])
            prompt = tokenizer.encode(row['prompt'], add_special_tokens=False)
            answer = tokenizer.encode(row['completion'], add_special_tokens=False)
            if (old.tokens[a:b].tolist() != prompt+answer
                    or old.labels[a:b].tolist() != [-100]*len(prompt)+answer):
                raise ValueError(f'Original row {i} differs from pinned BPE encoding')
            example, metadata = encode_row(row, proof)
            _token_row(dict(metadata, **example), TOKENIZER['vocab_size'])
            if decode_ids(example['input_ids'], proof) != row['prompt']+row['completion']:
                raise ValueError('Atomic symbol round trip failed')
            # Hash semantic data in order, excluding representation-dependent offsets.
            semantic.update(json.dumps([row.get('case_id'), row['task'], row['prompt'], row['completion']],
                separators=(',', ':')).encode()+b'\n')
            match = re.fullmatch(r'\^(\d+)([a-d]+)\?=', row['prompt'])
            counts[f'N{len(match[2])}/h{match[1]}'] += 1
            old_lengths.append(b-a); new_lengths.append(len(example['input_ids']))
            yield example, metadata

    _write_supervised(output, rows(), vocab_size=32000, provenance=provenance)
    new = ExampleCorpus(output, verify=True)
    rewritten = _records(new)
    fields = ('case_id', 'task', 'prompt', 'completion')
    if len(rewritten)!=len(records) or any(any(a.get(k)!=b.get(k) for k in fields)
            for a,b in zip(records,rewritten)):
        raise ValueError('Semantic examples or stored order changed')
    return dict(path=str(output), identity=new.identity, source_identity=old.identity,
        split=next(iter(splits)), examples=len(records), semantic_order_sha256=semantic.hexdigest(),
        symbols_are_single_tokens=True, counts=dict(counts),
        original_tokens=sum(old_lengths), atomic_tokens=sum(new_lengths),
        max_original_length=max(old_lengths), max_atomic_length=max(new_lengths))
