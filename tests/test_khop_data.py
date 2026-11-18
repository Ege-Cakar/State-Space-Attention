"""Moved k-hop data and sidecar modules: pinned outputs on small inputs, and the path-free corpus digest.

The pinned digests were computed when these modules were moved into the library and match, byte for
byte, the outputs of the run-folder originals on the same inputs.
"""
import hashlib
import json
from pathlib import Path
import random
import re
import shutil

import pytest

from needle_task.config import DataConfig
from needle_task.data import _generate_khop
from needle_task.slm import fresh_atomic, higher_hop, khop_data, matched_data
from needle_task.slm.corpus_digest import content_digest
from needle_task.slm.data import ExampleCorpus, write_corpus
from needle_task.slm.evaluate_with_hops import summarize
from needle_task.slm.posttrain_data import text_example
from needle_task.slm.prepare import _write_supervised
from needle_task.slm.symbol_encoding import SYMBOLS, TOKENIZER, encode_row

PROOF = dict(tokenizer=TOKENIZER, mapping={s: 3+i for i, s in enumerate(sorted(SYMBOLS))})
SMALL = [('train', 64, 100), ('validation', 16, 101), ('test', 16, 102)]
digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
source = lambda row: re.fullmatch(r'\^\d+([a-d]{256})\?=', row['prompt'])[1]


def khop(n, seed, length=256):
    rng = random.Random(seed); cfg = DataConfig(context_length=length, payload_vocab_size=4, khop_k=(0, 16))
    return [text_example(_generate_khop(cfg, rng), 'khop', i) for i in range(n)]


def corpus(path, rows, proof=PROOF):
    _write_supervised(path, (encode_row(r, proof) for r in rows), vocab_size=32000, provenance=dict(
        split='test', tokenizer=TOKENIZER, embedding_tokenizer=TOKENIZER, encoding_contract='native-id-identity-v1'))
    return str(path)


class BPE:  # one token per character, standing in for the pretrained tokenizer
    all_special_ids = [0, 1, 2]
    vocab_size = 32000
    def encode(self, text, add_special_tokens=False): return [100+ord(c) for c in text]
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return dict(input_ids=self.encode(text), offset_mapping=[(i, i+1) for i in range(len(text))])
    def convert_tokens_to_ids(self, symbol): return 100+ord(symbol)
    def decode(self, ids, **kwargs): return ''.join(chr(i-100) for i in ids)


@pytest.fixture
def priors(tmp_path):
    # The second corpus holds the first sources the seed-100 tranche would draw: they must be skipped.
    return [corpus(tmp_path/'p/a', khop(5, 11)), corpus(tmp_path/'p/b', list(higher_hop.generate_rows(4, 100, set()))+khop(3, 12)),
            corpus(tmp_path/'p/c', khop(4, 13))]


def test_generators_match_the_recorded_streams():
    assert digest(list(higher_hop.generate_rows(30, 100, set()))) == '87fe8a956fef6226e2f5bf93c9ec740b50f7c81b8ad68ec0b0af8da977e0ff86'
    prior = list(higher_hop.generate_rows(64, 100, set()))
    rows, audit = fresh_atomic.fresh_rows('higher', 64, 200, prior, extra_excluded={source(r) for r in khop(3, 4)})
    assert digest([list(rows), audit]) == 'ce6dfd797a82ce96f0f780406d800972b9b2487ca7d95601bbe5b2c8fff598b4'


def test_tranches_and_monitors_are_pinned(tmp_path, priors):
    khop_data.n256(tmp_path/'n256', PROOF, priors, splits=SMALL)
    first = list(higher_hop.generate_rows(4, 100, set()))
    stored = [json.loads(l) for l in (tmp_path/'n256/data/train/records.jsonl').read_text().splitlines()]
    assert not {source(r) for r in first} & {source(r) for r in stored}
    heldout = [corpus(tmp_path/f'atomic/n{n}', list(higher_hop.generate_rows(3, 50+n, set()))) for n in (1, 2)]
    khop_data.fresh(tmp_path/'fresh', PROOF, tmp_path/'n256', [*priors, str(tmp_path/'n256/data/test'), *heldout], examples=64)
    khop_data.extra880(tmp_path/'extra', PROOF, [str(tmp_path/'fresh/data/train'), str(tmp_path/'n256/data/test'), *heldout,
                                                 str(tmp_path/'n256/data/validation')], examples=64)
    test = corpus(tmp_path/'v1/khop-n8/test', khop(5, 3, 8), dict(tokenizer=TOKENIZER, mapping={s: 100+ord(s) for s in SYMBOLS}))
    khop_data.heldout(tmp_path/'atomic-out', PROOF, [test], BPE(), examples=5)
    write_corpus(tmp_path/'lang', [[3+i % 30000 for i in range(70000)]], vocab_size=32000, provenance=dict(split='test'))
    khop_data.monitors(tmp_path/'monitor', [(0, 'loss', str(tmp_path/'lang')), (2, 'task', corpus(tmp_path/'v1/val', khop(20, 9, 8)))])
    got = {name: content_digest(tmp_path/name) for name in ('n256/data/train', 'n256/data/validation', 'n256/data/test', 'fresh/data/train',
           'extra/data/train', 'atomic-out/data/heldout/n8', 'monitor/data/monitor/000', 'monitor/data/monitor/002')}
    assert got == PINNED


PINNED = {
    'n256/data/train': '7f2f6f1f0a10137996c5e3e43918e9357b2a690432ef51e9dde5dcd3dc95fdd4',
    'n256/data/validation': 'fe5fdf2c9bf21af3fe69f11006d660add92e05ed23a82e0ef2cf9520fa9858a9',
    'n256/data/test': 'd9ffc13e4f6bdc0d13acec9e7e7c0aa57132a895f25371555f72771ad1e5eac5',
    'fresh/data/train': 'f472e85e5e57cf7f9959f41ad557e7e391d39fab867d05aa99c55fda05fad02b',
    'extra/data/train': 'c0ce7ec99d1e540b4ab13832fe66b254a1302e494ed7de2f8dff74e41c379aff',
    'atomic-out/data/heldout/n8': '85ec8c3827f680e86e4cb763085e3a3fbd14a63825bccb9e790f34567e1b2c83',
    'monitor/data/monitor/000': '0bb79b63f61edfad808c9e0d247282df52e6ed274ef9f2a8828d18815dc3b0d0',
    'monitor/data/monitor/002': '3d5ff28131e68bec75d417dba968957c6f0aed0a1a92a032b1623cbf16cae881'}


def test_mixture_and_candidates_are_pinned(tmp_path, priors):
    recipe = json.loads((Path(__file__).resolve().parents[1]/'configs/400m/inputs/posttrain_v1_recipe.json').read_text())
    cells = {c['task']: c for c in matched_data.budget(recipe, 'all-fresh')['cells']}
    got = {task: digest(list(matched_data.candidates(cells[task], count=4, seed=17, tokenizer=None, documents=None, ruler=None,
                                                    tokenizer_path=None, output=None))) for task in ('khop', 'mqar')}
    sources = [dict(path=p, identity=ExampleCorpus(p).identity, native=False) for p in priors]
    order = [[(0, 1), (2, 0), (1, 3)], [(0, 0), (1, 0), (1, 1), (0, 2), (2, 1), (2, 2), (0, 3), (0, 4), (2, 3), (1, 2), (1, 4), (1, 5), (1, 6)]]
    matched_data.write_mixture(sources, tmp_path/'mix', order, dict(TOKENIZER), mode='all-fresh')
    got['mixture'] = content_digest(tmp_path/'mix')
    got['segments'] = digest(matched_data.segment_order(matched_data.budget(recipe, 'all-fresh')['cells'], 'all-fresh'))
    assert got == PINNED_MIX


PINNED_MIX = {
    'khop': 'c6befc4ae92fa8df3d274bcfb3ca1f42fdcf6f491ec500f495ee8f1125f4e5d2',
    'mqar': '239685e9d415b0b7eeede8bc6eab8651f93b56fae90c60e059e51295c7bdb975',
    'mixture': '609dcf65bfa7e3f9be64b8078f30dd3e23802548103271cc13b445b8ec721fc5',
    'segments': '073854590674849b4d1de1b073ddd23ab465e15b6dbe2751729940f3dfeaf3d2'}


def test_per_hop_summary():
    rows = list(higher_hop.generate_rows(6, 3, set()))
    refs = [encode_row(r, PROOF)[0]['labels'][len(r['prompt']):] for r in rows]
    preds = [ref if i % 2 else [PROOF['mapping']['~']]*len(ref) for i, ref in enumerate(refs)]
    groups = summarize([dict(r, prompt_length=len(r['prompt'])) for r in rows], preds, refs, PROOF['mapping']['~'])
    assert sum(g['examples'] for g in groups.values()) == 6 and sum(g['correct'] for g in groups.values()) == 3
    assert set(groups) == {'N256/h4', 'N256/h8', 'N256/h16'}


def test_symbol_proof_uses_the_tokenizer_s_single_tokens():
    proof = khop_data.symbol_proof(BPE())
    assert proof['tokenizer'] == TOKENIZER and proof['mapping'] == {s: 100+ord(s) for s in SYMBOLS}
    class Merged(BPE):
        def decode(self, ids, **kwargs): return 'x'
    with pytest.raises(ValueError):
        khop_data.symbol_proof(Merged())


def test_content_digest_ignores_location_and_provenance(tmp_path):
    path = corpus(tmp_path/'a', khop(3, 1))
    shutil.copytree(path, tmp_path/'b')
    manifest = json.loads((tmp_path/'b/manifest.json').read_text()); manifest['provenance'] = dict(moved='elsewhere')
    (tmp_path/'b/manifest.json').write_text(json.dumps(manifest))
    assert content_digest(tmp_path/'a') == content_digest(tmp_path/'b')
    tokens = bytearray((tmp_path/'b/tokens.bin').read_bytes()); tokens[0] ^= 1; (tmp_path/'b/tokens.bin').write_bytes(bytes(tokens))
    with pytest.raises(ValueError):
        content_digest(tmp_path/'b')
    assert content_digest(tmp_path/'b', verify=False) == content_digest(tmp_path/'a')


def test_bpe_generator_streams_and_guards():
    from needle_task.slm import khop_bpe_data
    from needle_task.slm.posttrain_data import seed_for
    assert [seed_for(khop_bpe_data.NAME, 1701, 'khop', f'n{n}', 'generate') for n in khop_bpe_data.NS][1] == 316359069
    rows = khop(4, 5, 100)
    for row in rows: khop_bpe_data.check_generated(row, 100)
    seen = khop_bpe_data.Cases(); seen.add(rows[0])
    with pytest.raises(ValueError):
        seen.add(dict(rows[0]), fresh=True)
    with pytest.raises(ValueError):
        khop_bpe_data.check_generated(dict(rows[1], completion='x'), 100)


def test_atomic_joint_and_exclusion_count_are_pinned(tmp_path, priors):
    from needle_task.slm.mix import merge_examples
    from needle_task.slm.posttrain_data import write_jsonl
    from needle_task.slm.prepare import prepare_supervised_jsonl
    cells = []
    for n in (100, 256, 512, 1024):  # a two-per-length stand-in for the BPE joint training set
        write_jsonl(tmp_path/f'n{n}.jsonl', khop(2, n, n))
        prepare_supervised_jsonl(tmp_path/f'n{n}.jsonl', tmp_path/f'cells/n{n}', format='text', split='train', tokenizer_name=TOKENIZER['name'],
                                 tokenizer_revision=TOKENIZER['revision'], prompt_add_special_tokens=False, completion_add_special_tokens=False,
                                 tokenizer=BPE())
        cells.append(str(tmp_path/f'cells/n{n}'))
    merge_examples(cells, tmp_path/'joint', shuffle=True, seed=100)
    khop_data.heldout(tmp_path/'atomic', PROOF, [], BPE(), joint=str(tmp_path/'joint'), joint_examples=8)
    assert content_digest(tmp_path/'atomic/data/joint-s100') == PINNED_JOINT
    sources = len({source(r) for p in priors for r in map(json.loads, (Path(p)/'records.jsonl').read_text().splitlines())})
    with pytest.raises(ValueError, match='recorded run excluded'):
        khop_data.n256(tmp_path/'n256', PROOF, priors, splits=SMALL, excluded_sources=sources+1)
    khop_data.n256(tmp_path/'n256', PROOF, priors, splits=SMALL, excluded_sources=sources)


PINNED_JOINT = '3456978b11d3dccede3b0a152d9b951293186ea8e1e7984593df016269a60e9b'
