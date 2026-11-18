"""K-hop corpora of the 400M continuations, regenerated from explicit input corpora.

bpe24960 runs khop_bpe_data (the BPE mixed-length training set); heldout re-encodes it and the posttrain-v1
k-hop test sets one token per symbol; n256, fresh and extra880 are the three N=256 tranches.

Each builder repeats the data step of the run that made the corpus: the same generator, seeds,
exclusion procedure, single-token symbol encoding and provenance fields. Only paths are arguments.
"""
import argparse
import itertools
from pathlib import Path
import re

from .data import ExampleCorpus, TokenCorpus, atomic_json, write_corpus
from .mix import _records
from .prepare import _write_supervised
from .symbol_encoding import SYMBOLS, TOKENIZER, encode_row, validate_mapping

N256 = re.compile(r'\^\d+([a-d]{256})\?=')


def symbol_proof(tokenizer):
    """The symbol-to-ID map: the pretrained tokenizer's own single token for each k-hop symbol."""
    mapping = {s: tokenizer.convert_tokens_to_ids(s) for s in sorted(SYMBOLS)}
    for symbol, token in mapping.items():
        if (token in tokenizer.all_special_ids or tokenizer.decode([token], skip_special_tokens=False,
                clean_up_tokenization_spaces=False) != symbol):
            raise ValueError('Pretrained tokenizer has no single-token form of '+repr(symbol))
    proof = dict(tokenizer=TOKENIZER, mapping=mapping)
    validate_mapping(proof)
    return proof


def _provenance(proof, **fields):
    return dict(split='train', tokenizer=proof['tokenizer'], embedding_tokenizer=TOKENIZER,
                encoding_contract='native-id-identity-v1', **fields)


def _write(path, rows, proof, provenance):
    _write_supervised(path, (encode_row(row, proof) for row in rows), vocab_size=32000, provenance=provenance)
    return ExampleCorpus(path, verify=True)


SPLITS = [('train', 28160, 100), ('validation', 768, 101), ('test', 768, 102)]


def n256(root, proof, priors, splits=SPLITS, excluded_sources=None):
    """khop-n256-h4-8-16: train/validation/test, seeds 100/101/102, new against prior N256 sources."""
    from .higher_hop import generate_rows
    excluded, prior_ids = set(), {}
    for path in priors:
        corpus = ExampleCorpus(path, verify=True); prior_ids[str(path)] = corpus.identity
        for row in _records(corpus):
            match = N256.fullmatch(row.get('prompt', ''))
            if match: excluded.add(match[1])
    if excluded_sources is not None and len(excluded) != excluded_sources:
        raise ValueError(f'{len(excluded)} prior N256 sources, the recorded run excluded {excluded_sources}')
    for split, count, seed in splits:
        provenance = _provenance(proof, recipe='khop-n256-h4-8-16-20261009-v1', generation_seed=seed,
                                 unique_examples=count, presentations=count, prior_corpora=prior_ids)
        provenance['split'] = split
        corpus = _write(Path(root)/'data'/split, list(generate_rows(count, seed, excluded)), proof, provenance)
        if corpus.manifest['examples'] != count: raise ValueError('Generated split count differs')


def fresh(root, proof, tranche, extra, *, examples=28160, seed=200):
    """fresh-more-higher: one tranche new against the khop-n256 splits and every listed k-hop corpus."""
    from .fresh_atomic import exclusion_units, fresh_rows
    prior, corpora, units = {}, [], set()
    for split in ('train', 'validation', 'test'):
        path = Path(tranche)/'data'/split; corpus = ExampleCorpus(path, verify=True)
        prior[str(path)] = corpus.identity; corpora.append(corpus)
    for path in map(str, extra):
        if path in prior: continue
        corpus = ExampleCorpus(path, verify=True); prior[path] = corpus.identity
        for row in _records(corpus):
            if re.fullmatch(r'\^\d+[abcd]{256}\?=', row.get('prompt', '')): units.update(exclusion_units('higher', row))
    rows, audit = fresh_rows('higher', examples, seed, itertools.chain.from_iterable(_records(c) for c in corpora),
                             extra_excluded=units)
    provenance = _provenance(proof, recipe='fresh-hard-continuation-20261011-v1', kind='higher', generation_seed=seed,
        unique_examples=examples, presentations=examples, prior_corpora=prior, novelty_audit=audit)
    corpus = _write(Path(root)/'data/train', rows, proof, provenance)
    if not audit['complete'] or corpus.manifest['provenance'] != provenance: raise ValueError('Freshness audit incomplete')
    atomic_json(Path(root)/'novelty-audit.json', audit)


def extra880(root, proof, sources, *, examples=56320, seed=300):
    """khop-extra880: one tranche new against the listed corpora and, transitively, their prior corpora."""
    from .fresh_atomic import exclusion_units, fresh_rows
    prior = {str(p): ExampleCorpus(p, verify=True).identity for p in sources}
    pending, seen, excluded, count = list(prior), set(), set(), 0
    while pending:
        path = pending.pop()
        if path in seen: continue
        corpus = ExampleCorpus(path, verify=True)
        if corpus.identity != prior[path]: raise ValueError('Prior dataset identity changed')
        seen.add(path)
        for path2, digest in corpus.manifest['provenance'].get('prior_corpora', {}).items():
            if path2 in prior and prior[path2] != digest: raise ValueError('Conflicting corpus identity')
            prior[path2] = digest; pending.append(path2)
        for row in _records(corpus):
            if re.fullmatch(r'\^\d+[abcd]{256}\?=', row.get('prompt', '')):
                excluded.update(exclusion_units('higher', row)); count += 1
    rows, novelty = fresh_rows('higher', examples, seed, [], extra_excluded=excluded)
    provenance = _provenance(proof, recipe='khop-extra-frozen-20261015-v1', generation_seed=seed,
                             unique_examples=examples, presentations=examples, prior_corpora=prior)
    corpus = _write(Path(root)/'data/train', rows, proof, provenance)
    if corpus.manifest['examples'] != examples or not novelty['complete']: raise ValueError('Incomplete fresh corpus')
    atomic_json(Path(root)/'novelty-audit.json', dict(novelty, historical_n256_records=count))


def bpe24960(root, priors):
    """khop-bpe24960: khop_bpe_data's fresh N 100/256/512/1,024 training set, new against (role, path) cells."""
    from .khop_bpe_data import prepare_data
    plan = dict(tokenizer=TOKENIZER, prior_corpora=[dict(path=str(path), identity=ExampleCorpus(path, verify=True).identity, role=role)
                                                    for role, path in priors])
    root = Path(root); root.mkdir(parents=True, exist_ok=True); atomic_json(root/'plan.json', plan)
    prepare_data(root, plan)


def heldout(root, proof, tests, tokenizer, examples=500, joint=None, joint_examples=24960):
    """khop-atomic-tokens: the BPE k-hop joint training set and the posttrain-v1 k-hop test sets, one token per symbol."""
    from .khop_bpe_data import NS, Cases
    from .prepare_symbols import convert
    seen = Cases()
    if joint is not None:
        train = convert(joint, Path(root)/'data/joint-s100', proof, expected_identity=ExampleCorpus(joint, verify=True).identity,
                        tokenizer=tokenizer)
        if (train['examples'] != joint_examples or train['split'] != 'train' or train['max_atomic_length'] > 8192
                or any(sum(v for k, v in train['counts'].items() if k.startswith(f'N{n}/')) != joint_examples//4 for n in NS)):
            raise ValueError('Atomic training exposure differs')
        for row in _records(ExampleCorpus(train['path'], verify=True)): seen.add(row, fresh=True)
    for path in tests:
        name = Path(path).parent.name.removeprefix('khop-')
        result = convert(path, Path(root)/'data/heldout'/name, proof,
                         expected_identity=ExampleCorpus(path, verify=True).identity, tokenizer=tokenizer)
        if result['split'] != 'test' or result['examples'] != examples: raise ValueError('Held-out exposure differs')
        for row in _records(ExampleCorpus(result['path'], verify=True)): seen.add(row, fresh=True)


def monitors(root, cells):
    """khop-fresh-n100-h2 monitors: 65,536 language-test tokens, or the first 16 validation rows of a cell."""
    for index, kind, path in cells:
        out = Path(root)/'data/monitor'/f'{int(index):03d}'
        if kind == 'loss':
            corpus = TokenCorpus(path, verify=True)
            if len(corpus.tokens) < 65536: raise ValueError('Language corpus too short')
            write_corpus(out, [corpus.tokens[:65536]], vocab_size=corpus.manifest['vocab_size'],
                provenance=dict(corpus.manifest['provenance'], monitoring=dict(parent_identity=corpus.identity,
                    first_tokens=65536, note='Fixed held-out test-derived language monitor; not independent final evidence')))
            continue
        corpus = ExampleCorpus(path, verify=True); records = _records(corpus)
        if kind != 'task' or len(records) < 16: raise ValueError('Monitor needs a loss corpus or a 16-row task cell')
        def subset():
            for j in range(16):
                a, b = map(int, corpus.offsets[j:j+2])
                yield dict(input_ids=corpus.tokens[a:b], labels=corpus.labels[a:b]), records[j]
        _write_supervised(out, subset(), vocab_size=corpus.manifest['vocab_size'],
            provenance=dict(corpus.manifest['provenance'], monitoring=dict(parent_identity=corpus.identity, rows=list(range(16)))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus', choices=('bpe24960', 'n256', 'fresh', 'extra880', 'heldout', 'monitors'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tokenizer', help='Local snapshot of the pinned pretrained tokenizer')
    p.add_argument('--input', action='append', default=[], help='Input corpus (repeatable; meaning per corpus)')
    p.add_argument('--tranche', help='fresh: the khop-n256 root')
    p.add_argument('--joint', help='heldout: the BPE k-hop joint training set to re-encode as well')
    p.add_argument('--excluded', type=int, help='n256: the recorded number of distinct prior N256 sources')
    p.add_argument('--prior', nargs=2, action='append', default=[], metavar=('ROLE', 'PATH'), help='bpe24960 prior cell')
    p.add_argument('--monitor', nargs=3, action='append', default=[], metavar=('INDEX', 'KIND', 'PATH'))
    a = p.parse_args(argv)
    if a.corpus == 'monitors': return monitors(a.output, a.monitor)
    if a.corpus == 'bpe24960': return bpe24960(a.output, a.prior)  # reads the tokenizer from the Hugging Face cache
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    if tokenizer.vocab_size != TOKENIZER['vocab_size']: raise ValueError('Pretrained vocabulary size differs')
    proof = symbol_proof(tokenizer)
    if a.corpus == 'n256': n256(a.output, proof, a.input, excluded_sources=a.excluded)
    elif a.corpus == 'fresh': fresh(a.output, proof, a.tranche, a.input)
    elif a.corpus == 'extra880': extra880(a.output, proof, a.input)
    else: heldout(a.output, proof, a.input, tokenizer, joint=a.joint)


if __name__ == '__main__':
    main()
