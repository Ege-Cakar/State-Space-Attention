"""Explicit single-symbol representation using the unchanged pretrained vocabulary."""
import re

TOKENIZER = dict(name='mistralai/Mistral-7B-v0.1',
                 revision='27d67f1b5f57dc0953326b2601d68371d40ea8da', vocab_size=32000)
SYMBOLS = set('abcd0123456789^?=~$')


def validate_mapping(proof):
    mapping = proof.get('mapping', {})
    if (proof.get('tokenizer') != TOKENIZER or set(mapping) != SYMBOLS
            or any(type(i) is not int or not 0 <= i < TOKENIZER['vocab_size'] for i in mapping.values())
            or len(set(mapping.values())) != len(mapping)
            or set(mapping.values()) & set(proof.get('special_ids', [0, 1, 2]))):
        raise ValueError('Incomplete or unsafe mapping into the existing vocabulary')
    return mapping


def encode_row(row, proof):
    mapping = validate_mapping(proof)
    prompt, answer = row.get('prompt', ''), row.get('completion', '')
    match = re.fullmatch(r'\^(0|[1-9]|1[0-6])([a-d]+)\?=', prompt)
    if row.get('task') != 'khop' or not match:
        raise ValueError('Expected the existing four-symbol, zero-to-sixteen-hop task')
    k, text = int(match[1]), match[2]
    if any(a == b for a, b in zip(text, text[1:])):
        raise ValueError('Consecutive source symbols must differ')
    previous, last = [], {}
    for i, symbol in enumerate(text):
        previous.append(last.get(symbol)); last[symbol] = i
    indices, live = list(range(len(text))), [True]*len(text)
    for _ in range(k):
        for i, j in enumerate(indices):
            if live[i]:
                p = previous[j]
                live[i] = p is not None
                if p is not None: indices[i] = p+1
    expected = ''.join(text[j] if ok else '~' for j, ok in zip(indices, live))
    if answer != expected:
        raise ValueError('Provided target differs from the independent predecessor-table oracle')
    prompt_ids, answer_ids = ([mapping[c] for c in s] for s in (prompt, answer))
    start = 1+len(match[1])
    metadata = dict(row, prompt_length=len(prompt_ids), source_spans=[
        dict(start=start+j, end=start+j+1, unit='token') for j in indices])
    return dict(input_ids=prompt_ids+answer_ids, labels=[-100]*len(prompt_ids)+answer_ids), metadata


def decode_ids(ids, proof):
    """Round-trip prepared data only; model generation remains unconstrained."""
    inverse = {i: c for c, i in validate_mapping(proof).items()}
    if any(i not in inverse for i in ids):
        raise ValueError('Token is outside the diagnostic symbol alphabet')
    return ''.join(inverse[i] for i in ids)
