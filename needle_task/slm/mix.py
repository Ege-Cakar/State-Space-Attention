"""Merge prepared supervised corpora once each, with explicit ordering policy."""
import argparse
import json
from pathlib import Path
import random
from fractions import Fraction

from .data import ExampleCorpus, file_hash
from .prepare import _jsonl, _token_row, _write_supervised


def _records(corpus):
    info = corpus.manifest.get('records')
    if not isinstance(info, dict):
        raise ValueError(f'Prepared source has no records metadata: {corpus.root}')
    path = corpus.root / info['path']
    if path.stat().st_size != info['bytes'] or file_hash(path) != info['sha256']:
        raise ValueError(f'Prepared source records hash mismatch: {corpus.root}')
    rows = list(_jsonl(path))
    if len(rows) != corpus.manifest['examples']:
        raise ValueError(f'Prepared source record count mismatch: {corpus.root}')
    return rows


def merge_examples(sources, output, *, shuffle, seed, embedding_tokenizer=None,
                   native_id_sources=None, phase_fraction=None):
    """Include every row once; optionally attest native MQAR IDs without remapping."""
    if not isinstance(sources, (list, tuple)) or not sources:
        raise ValueError('sources must be a nonempty explicitly ordered list')
    if not isinstance(shuffle, bool):
        raise ValueError('shuffle policy must be explicit')
    if type(seed) is not int:
        raise ValueError('seed must be an explicit integer')
    paths = [Path(source).resolve() for source in sources]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate source would introduce hidden weighting')
    corpora = [ExampleCorpus(path, verify=True) for path in paths]
    tokenizer = corpora[0].manifest['provenance'].get('tokenizer')
    vocab_size = corpora[0].manifest['vocab_size']
    bridge = embedding_tokenizer is not None or native_id_sources is not None
    if bridge:
        if (not isinstance(embedding_tokenizer, dict)
                or set(embedding_tokenizer) != {'name', 'revision', 'vocab_size'}
                or any(not isinstance(embedding_tokenizer[k], str) or not embedding_tokenizer[k].strip()
                       for k in ('name', 'revision'))
                or type(embedding_tokenizer['vocab_size']) is not int
                or not 2 <= embedding_tokenizer['vocab_size'] <= 65536):
            raise ValueError('embedding_tokenizer requires complete name, revision and vocab_size identity')
        if not isinstance(native_id_sources, dict) or not native_id_sources:
            raise ValueError('native_id_sources must explicitly pin at least one source identity')
        if any(not isinstance(p, str) or p != str(Path(p).resolve()) or Path(p) not in paths
               for p in native_id_sources):
            raise ValueError('Unknown native source; keys must be resolved source paths')
        vocab_size = embedding_tokenizer['vocab_size']
        tokenizer = {'name': 'mixed-encodings', 'revision': 'native-id-identity-v1',
                     'vocab_size': vocab_size}
    for path, corpus in zip(paths, corpora):
        if corpus.manifest['vocab_size'] != vocab_size:
            raise ValueError('All mixed sources must use the same vocabulary size')
        if bridge and str(path) in native_id_sources:
            if native_id_sources[str(path)] != corpus.identity:
                raise ValueError(f'Native source identity mismatch: {path}')
        elif corpus.manifest['provenance'].get('tokenizer') != (embedding_tokenizer if bridge else tokenizer):
            raise ValueError('All mixed sources must have identical tokenizer identities')
    records = [_records(corpus) for corpus in corpora]
    if bridge:
        for path, metadata in zip(paths, records):
            if str(path) in native_id_sources and any(row.get('task') != 'mqar' for row in metadata):
                raise ValueError(f'Native ID sources require every records.task to be mqar: {path}')
    order = [(source, row) for source, corpus in enumerate(corpora)
             for row in range(corpus.manifest['examples'])]
    if phase_fraction is not None:
        fraction = Fraction(str(phase_fraction))
        if not shuffle or not 0 < fraction < 1:
            raise ValueError('Phase balancing requires shuffle and fraction in (0,1)')
        phases = [[], []]; rng = random.Random(seed)
        for source, corpus in enumerate(corpora):
            rows = [(source,row) for row in range(corpus.manifest['examples'])]
            cut = fraction*len(rows)
            if cut.denominator != 1:
                raise ValueError('Every source must permit an exact phase split')
            rng.shuffle(rows); phases[0].extend(rows[:int(cut)]); phases[1].extend(rows[int(cut):])
        for phase in phases:
            rng.shuffle(phase)
        order = phases[0]+phases[1]
    elif shuffle:
        random.Random(seed).shuffle(order)

    def rows():
        for source, row in order:
            corpus = corpora[source]
            a, b = map(int, corpus.offsets[row:row + 2])
            example = {'input_ids': corpus.tokens[a:b].astype('int64').tolist(),
                       'labels': corpus.labels[a:b].astype('int64').tolist()}
            if bridge and str(paths[source]) in native_id_sources:
                _token_row({**records[source][row], **example}, vocab_size)
            yield example, records[source][row]

    provenance = {
        'format': 'supervised-mixture', 'tokenizer': tokenizer,
        'sources': [{'path': str(path), 'identity': corpus.identity,
                     'examples': corpus.manifest['examples']}
                    for path, corpus in zip(paths, corpora)],
        'mix_policy': {'shuffle': shuffle, 'seed': seed,
                       'weighting': 'each_example_once', 'source_order': 'explicit'}}
    if bridge:
        provenance.update(encoding_contract='native-id-identity-v1',
                          embedding_tokenizer=dict(embedding_tokenizer))
        provenance['mix_policy'].update(native_id_mapping='identity',
                                       native_id_sources=dict(native_id_sources))
        for source, corpus in zip(provenance['sources'], corpora):
            original = corpus.manifest['provenance']
            source.update(tokenizer=original.get('tokenizer'), split=original.get('split'),
                          source_encoding='native-ids' if source['path'] in native_id_sources
                          else 'embedding-tokenizer-ids')
    if phase_fraction is not None:
        provenance['mix_policy'].update(phase_fraction=float(fraction),phase_balance='exact_per_source')
    return _write_supervised(output, rows(), vocab_size=vocab_size, provenance=provenance)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', action='append', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shuffle', action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--encoding-contract', type=Path)
    parser.add_argument('--phase-fraction', type=float)
    args = parser.parse_args(argv)
    contract = {}
    if args.encoding_contract is not None:
        contract = json.loads(args.encoding_contract.read_text())
        if (not isinstance(contract, dict) or set(contract) != {'embedding_tokenizer', 'native_id_sources'}
                or any(value is None for value in contract.values())):
            raise ValueError('encoding contract requires exactly non-null embedding_tokenizer and native_id_sources')
    print(json.dumps(merge_examples(args.source, args.output, shuffle=args.shuffle,
                                    seed=args.seed, phase_fraction=args.phase_fraction,
                                    **contract), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
