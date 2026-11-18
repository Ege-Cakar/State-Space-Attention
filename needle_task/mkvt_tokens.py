"""Matched MKVT representation ablation: fixed eligibility membership, no new cue."""
from functools import lru_cache
from itertools import product
import random
import string

MODES = ('legacy', 'characters', 'atomic_keys', 'atomic_values', 'atomic_both')
ELIGIBLE_KEYS = 32
DISTRACTOR_KEYS = 800  # 32 / 832 = 26**2 / 26**3, the original eligibility fraction.


@lru_cache(maxsize=1)
def vocabulary():
    names = [''.join(x) for x in product(string.ascii_lowercase, repeat=3)]
    rng = random.Random(20260913)  # Protocol vocabulary; independent of model/data seeds.
    keys = rng.sample([x for x in names if x.startswith('a')], ELIGIBLE_KEYS)
    keys += rng.sample([x for x in names if not x.startswith('a')], DISTRACTOR_KEYS)
    return tuple(keys), tuple(f'{i:02d}' for i in range(100))


def active(cfg):
    return getattr(cfg, 'mkvt_tokenization', 'legacy') != 'legacy'


def validate(cfg):
    if getattr(cfg, 'mkvt_tokenization', 'legacy') not in MODES:
        raise ValueError('Unknown MKVT tokenization')
    if active(cfg) and (cfg.task not in ('lm_text', 'lm_vt') or cfg.key_length != 3
            or cfg.value_length != 2 or cfg.chain_length != 1 or cfg.alias_query != 'name'
            or cfg.trigger_token != 'a' or cfg.query_predictability != 1):
        raise ValueError('MKVT tokenization ablation requires single-hop name queries, '
                         'three-letter keys, two-digit values, and eligibility prefix a')


def token_names():
    keys, values = vocabulary()
    return [f'<K:{x}>' for x in keys] + [f'<V:{x}>' for x in values]


def item(cfg, rng, split, tokenizer):
    """All coordinates and lengths below are model-token coordinates, including the answer."""
    from .data import _lm_vt_docs, sample_range, SPLICE_GAP, require_torch
    validate(cfg)
    torch = require_torch()
    keys, values = vocabulary()
    b, k = sample_range(cfg.num_pairs, rng), sample_range(cfg.num_triggered, rng)
    if not 1 <= k <= min(b, ELIGIBLE_KEYS) or b > len(values) or b-k > DISTRACTOR_KEYS:
        raise ValueError('MKVT load exceeds the distinct key/value pools')
    names = rng.sample(keys[:ELIGIBLE_KEYS], k) + rng.sample(keys[ELIGIBLE_KEYS:], b-k)
    vals = rng.sample(values, b)
    q = rng.randrange(k)
    atomic_keys = cfg.mkvt_tokenization in ('atomic_keys', 'atomic_both')
    atomic_values = cfg.mkvt_tokenization in ('atomic_values', 'atomic_both')

    def encode(text, kind, atomic):
        return [tokenizer.stoi[f'<{kind}:{text}>']] if atomic else tokenizer.encode(text)

    key_ids = [encode(x, 'K', atomic_keys) for x in names]
    value_ids = [encode(x, 'V', atomic_values) for x in vals]
    lead, equals, end = map(tokenizer.encode, ('VAR ', ' = ', ' . '))
    statements = [lead+a+equals+v+end for a, v in zip(key_ids, value_ids)]
    query = tokenizer.encode('?') + key_ids[q] + tokenizer.encode('=')
    answer = value_ids[q]
    suffix = tokenizer.encode('$')
    length = sample_range(cfg.context_length, rng)
    budget = length - sum(map(len, statements)) - len(query) - len(answer) - len(suffix)
    if budget < 4*b:
        raise ValueError('MKVT context is too short for this load plus natural text')
    docs = _lm_vt_docs(cfg.text_path, split, cfg.lm_min_doc_chars)
    doc = tokenizer.encode(docs[rng.randrange(len(docs))][:budget])
    if len(doc) != budget:
        raise ValueError('MKVT tokenization ablation needs documents long enough for the token budget')
    for _ in range(60):
        offsets = sorted(rng.randrange(len(doc)+1) for _ in statements)
        order = rng.sample(range(b), b)
        if len(doc)-offsets[order.index(q)] > SPLICE_GAP:
            break
    else:
        raise RuntimeError('MKVT: no legal splice layout')

    ids, starts, prev = [], {}, 0
    for off, index in zip(offsets, order):
        ids.extend(doc[prev:off]); starts[index] = len(ids)
        ids.extend(statements[index]); prev = off
    ids.extend(doc[prev:]); ids.extend(query)
    a = len(ids)
    ids.extend(answer); ids.extend(suffix)
    assert len(ids) == length
    source = starts[q] + len(lead) + len(key_ids[q]) + len(equals)
    mask = torch.zeros(length, dtype=torch.bool)
    mask[a:a+len(answer)] = True
    return dict(input_ids=torch.tensor(ids, dtype=torch.long), answer_mask=mask,
                answer_start=a, answer=tuple(answer), sequence=tuple(ids),
                needle_spans=((starts[q], len(statements[q])),),
                answer_spans=((source, len(answer)),),
                answer_source_map=tuple((a+i, source+i) for i in range(len(answer))))
