"""Data of k-hop induction inside 8K inputs, from a spec (configs/400m/data/khop-haystack*.json).

python experiments/slm/khop_haystack_data.py --spec SPEC --tokenizer TOK --output OUT

kind 'filler': fresh SlimPajama documents past the pretraining cursor, the reserved language-test corpus and the
  documents of the `after` pools (re-verified in stream order), written as whole-document token pools OUT/<pool>.
kind 'corpora': per source group, new 256-symbol k-hop sources (seed, count) drawn against every prior N=256 corpus
  (the listed `priors` and, transitively, their recorded prior corpora) and against the earlier groups; each corpus
  OUT/data/<name> places that group's blocks in consecutive windows of its filler pool (khop_haystack_data.haystack_rows).
OUT/complete.json is written last.
"""
import argparse
import itertools
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from needle_task.slm import khop_haystack as hay  # noqa: E402
from needle_task.slm.data import ExampleCorpus, TokenCorpus, atomic_json  # noqa: E402
from needle_task.slm.khop_haystack_data import filler_pools, haystack_rows  # noqa: E402

N256 = re.compile(r'\^\d+([a-d]{256})\?=')


def filler(spec, out, tokenizer):
    pretrain = TokenCorpus(spec['pretrain']); n = spec['replay_check_documents']
    prefix = [pretrain.tokens[int(a):int(b)].tolist() for a, b in zip(pretrain.offsets[:n], pretrain.offsets[1:n+1])]
    reserved = json.loads(Path(spec['reserved']).read_text())['document_hashes']
    blocked = {json.loads(line) for line in Path(spec['blocked']).read_text().splitlines()}
    earlier = [h for p in spec['after'] for h in Path(p, 'document_hashes.txt').read_text().split()]
    last = [json.loads(Path(p, 'selection.json').read_text()) for p in spec['after']]
    if len(earlier) != sum(s['documents'] for s in last): raise ValueError('Earlier pool hashes incomplete')
    stats = filler_pools([(out/name, size) for name, size in spec['pools']], pretrain.manifest['provenance'], tokenizer,
                         reserved=[*reserved, *earlier], consumed_prefix=prefix, blocked=blocked)
    if last and stats[0]['first_source_document'] <= last[-1]['last_source_document']: raise ValueError('New pool overlaps the earlier pools')
    atomic_json(out/'complete.json', dict(pools=dict(zip([name for name, _ in spec['pools']], stats)), replay_check_documents=n,
                                          reserved_documents=len(reserved), blocked_task_documents=len(blocked), after_documents=len(earlier)))


def prior_sources(roots):
    """Sources of every prior N=256 k-hop row: the roots and, transitively, every corpus their provenance lists as prior."""
    pending, recorded, identities, sources = [str(r) for r in roots], {}, {}, set()
    while pending:
        path = pending.pop()
        if path in identities: continue
        corpus = ExampleCorpus(path, verify=True); identities[path] = corpus.identity
        if recorded.get(path, corpus.identity) != corpus.identity: raise ValueError('Prior corpus changed: '+path)
        for prior, identity in corpus.manifest['provenance'].get('prior_corpora', {}).items():
            if recorded.setdefault(prior, identity) != identity: raise ValueError('Conflicting prior identity: '+prior)
            pending.append(prior)
        with open(corpus.root/corpus.manifest['records']['path']) as f:  # streamed: haystack records are large
            for line in f:
                prompt = json.loads(line).get('prompt')
                match = N256.fullmatch(prompt) if isinstance(prompt, str) else None
                if match: sources.add(match[1])
    return sources, dict(sorted(identities.items()))


def corpora(spec, out, tokenizer):
    from needle_task.slm.higher_hop import generate_rows
    from needle_task.slm.khop_data import symbol_proof
    from needle_task.slm.prepare import _write_supervised
    from needle_task.slm.symbol_encoding import TOKENIZER, encode_row
    proof = symbol_proof(tokenizer); excluded, priors = prior_sources(spec['priors']); historical = len(excluded)
    for group in spec['sources']:  # in order: a later group's sources are new against the earlier groups' too
        rows = list(generate_rows(group['examples'], group['seed'], excluded))
        for c in group['corpora']:
            pool = TokenCorpus(c['filler'], verify=True); test = c['name'] != 'train'
            provenance = dict(split='test' if test else 'train', **(dict(test_set=c['name']) if test else {}),
                              tokenizer=proof['tokenizer'], embedding_tokenizer=TOKENIZER, encoding_contract='native-id-identity-v1',
                              recipe=hay.RECIPE, layout=hay.LAYOUT, source_seed=group['seed'], offset_seed=c['offset_seed'],
                              unique_examples=len(rows), presentations=len(rows), prior_corpora=priors,
                              filler=dict(path=str(pool.root), identity=pool.identity, first_token=0))
            placements = list(itertools.islice(itertools.cycle(c['placements']), len(rows)))
            _write_supervised(out/'data'/c['name'], haystack_rows(rows, lambda r: encode_row(r, proof), pool.tokens, placements,
                                                                  c['offset_seed']), vocab_size=32000, provenance=provenance)
    if len(excluded) != historical+sum(g['examples'] for g in spec['sources']): raise ValueError('New sources repeat')
    atomic_json(out/'complete.json', dict(excluded_historical_sources=historical, prior_corpora=priors))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--spec', type=Path, required=True); p.add_argument('--tokenizer', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv); spec = json.loads(a.spec.read_text())
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    (filler if spec['kind'] == 'filler' else corpora)(spec, a.output, tokenizer)


if __name__ == '__main__':
    main()
