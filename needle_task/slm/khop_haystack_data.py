"""K-hop in a haystack: fresh pretraining-stream filler past the frozen cursor, and the rows built on it."""
import json
from pathlib import Path
import random
import re

from .data import atomic_json, write_corpus
from .posttrain_data import digest


def filler_pools(pools, spec, tokenizer, *, reserved, consumed_prefix, rows=None, blocked=(), batch=1000):
    """Replay the pinned pretraining stream and write disjoint whole-document token pools.

    Skips the `source_documents_consumed` documents pretraining read; the first of them must encode
    to `consumed_prefix` (the pretraining corpus's first documents), which checks the replay early.
    The next fresh documents must be exactly `reserved` (the reserved language-test corpus, in
    order), which checks the cursor. `pools` is [(output_dir, minimum_input_tokens), ...], filled in
    stream order after that. Documents whose normalized-text hash was consumed, reserved, `blocked`
    or already used are skipped. Each document is BOS + text + EOS, as in pretraining. Returns
    per-pool statistics.
    """
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(spec['dataset'], revision=spec['dataset_revision'], split=spec['split'], streaming=True)
        if spec['shuffle_buffer']: rows = rows.shuffle(seed=spec['seed'], buffer_size=spec['shuffle_buffer'])
    rows = iter(rows); seen = set(blocked); cursor = spec['source_documents_consumed']; skipped = [0]
    for index in range(cursor):
        try: text = next(rows)[spec['text_field']]
        except StopIteration: raise ValueError('Source ended before the pretraining cursor') from None
        seen.add(digest(text))
        if index < len(consumed_prefix):
            ids = [tokenizer.bos_token_id, *tokenizer([text], add_special_tokens=False)['input_ids'][0], tokenizer.eos_token_id]
            if ids != list(consumed_prefix[index]): raise ValueError(f'Replay differs from pretraining at document {index}')
        if (index+1) % 1000000 == 0: print(json.dumps(dict(replayed_documents=index+1, of=cursor)), flush=True)

    def encode(pending):
        bodies = tokenizer([text for _, _, text in pending], add_special_tokens=False)['input_ids']
        for (index, identity, _), body in zip(pending, bodies):
            if body: yield index, identity, [tokenizer.bos_token_id, *body, tokenizer.eos_token_id]

    def fresh():
        pending = []
        for index, row in enumerate(rows, cursor):
            text = row[spec['text_field']]; identity = digest(text)
            if identity in seen: skipped[0] += 1; continue
            seen.add(identity); pending.append((index, identity, text))
            if len(pending) == batch: yield from encode(pending); pending = []
        yield from encode(pending)
        raise ValueError('Source ended before the requested filler budget')

    documents = fresh()
    for expected in reserved:
        if next(documents)[1] != expected: raise ValueError('Replay differs from the reserved test corpus')
    results = []
    for output, minimum in pools:
        stats = dict(minimum_input_tokens=minimum, input_tokens=0, documents=0); hashes = []

        def take():
            while stats['input_tokens'] < minimum:
                index, identity, ids = next(documents)
                stats.setdefault('first_source_document', index); stats['last_source_document'] = index
                stats['input_tokens'] += len(ids); stats['documents'] += 1; hashes.append(identity)
                yield ids
        provenance = dict(format='khop-haystack-filler', source_stream=spec, source_cursor=cursor,
                          reserved_documents=len(reserved), minimum_input_tokens=minimum,
                          policy=dict(add_document_bos=True, add_document_eos=True, whole_documents=True,
                                      normalized_document_dedup=True))
        write_corpus(output, take(), vocab_size=tokenizer.vocab_size, provenance=provenance)
        Path(output, 'document_hashes.txt').write_text(''.join(h+'\n' for h in hashes))
        stats['duplicates_or_blocked_skipped_so_far'] = skipped[0]
        atomic_json(Path(output)/'selection.json', stats); results.append(stats)
    return results


def haystack_example(encoded, metadata, filler, offset, placement):
    """filler[:offset] + '^k{source}' + filler[offset:] + '?=' + answer, loss on the answer only.

    `encoded`/`metadata` are a plain k-hop row as encoded for the k-hop post-training (prompt '^k{source}?=', then the
    answer); its source spans move with the block.
    """
    ids, n = encoded['input_ids'], metadata['prompt_length']
    if not 0 <= offset <= len(filler) or encoded['labels'] != [-100]*n + ids[n:]:
        raise ValueError('Expected a plain answer-only k-hop row and an in-range offset')
    block, query, answer = ids[:n-2], ids[n-2:n], ids[n:]
    out = [*filler[:offset], *block, *filler[offset:], *query, *answer]
    spans = [dict(s, start=s['start']+offset, end=s['end']+offset) for s in metadata['source_spans']]
    hops = int(re.fullmatch(r'\^(\d+)[a-d]+\?=', metadata['prompt'])[1])
    meta = dict(metadata, prompt_length=len(out)-len(answer), source_spans=spans,
                haystack=dict(hops=hops, placement=placement, block_offset=offset, block_tokens=len(block),
                              filler_tokens=len(filler)))
    return dict(input_ids=out, labels=[-100]*(len(out)-len(answer)) + answer), meta


def haystack_rows(plain, encode, pool, placements, seed, *, total=8192):
    """Yield (example, metadata) per plain row, each with the next `total`-length worth of filler.

    `pool` is a 1-D token array read in order from 0 (whole windows, no reuse); `placements` gives
    'start' (offset 0) or 'uniform' (offset uniform over 0..filler length, drawn from Random(seed)).
    """
    rng, cursor = random.Random(seed), 0
    for row, placement in zip(plain, placements, strict=True):
        encoded, metadata = encode(row)
        need = total - len(encoded['input_ids'])
        filler = pool[cursor:cursor+need].tolist()
        if len(filler) != need: raise ValueError('Filler pool exhausted')
        offset = {'start': 0, 'uniform': None}[placement]
        if offset is None: offset = rng.randint(0, need)
        example, meta = haystack_example(encoded, metadata, filler, offset, placement)
        meta['haystack']['filler_start'] = cursor; cursor += need
        yield example, meta
