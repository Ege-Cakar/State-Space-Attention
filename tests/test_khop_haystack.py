import copy
from fractions import Fraction
import functools
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from needle_task.slm import khop_haystack as hay
from needle_task.slm.data import TokenCorpus
from needle_task.slm.khop_haystack_data import filler_pools, haystack_rows
from needle_task.slm.matched_continuation import is_matched, schedule_fraction
from needle_task.slm.posttrain_data import digest


class Tokenizer:
    bos_token_id, eos_token_id, vocab_size = 1, 2, 64

    def __call__(self, texts, add_special_tokens):
        assert not add_special_tokens
        return dict(input_ids=[[3 + ord(c) % 60 for c in t] for t in texts])


SPEC = dict(dataset='x', dataset_revision='r', split='train', shuffle_buffer=0, seed=0, text_field='text',
            source_documents_consumed=3)


def stream(texts):
    return [dict(text=t) for t in texts]


def test_pools_follow_the_stream_after_cursor_and_reserved(tmp_path):
    texts = ['aa', 'bb', 'cc',      # consumed by pretraining
             'dd', 'BB ',           # reserved test document; normalized repeat of a consumed one
             'eee', 'ff', 'blk', 'eee', '', 'ggggg', 'hh', 'ii']
    pools = [(tmp_path/'eval', 7), (tmp_path/'train', 5)]
    ids = lambda t: [1, *Tokenizer()([t], False)['input_ids'][0], 2]
    stats = filler_pools(pools, SPEC, Tokenizer(), reserved=[digest('dd')], consumed_prefix=[ids('aa'), ids('bb')],
                         rows=stream(texts), blocked={digest('blk')}, batch=2)
    docs = {name: TokenCorpus(tmp_path/name, verify=True) for name in ('eval', 'train')}
    split = lambda c: [c.tokens[a:b].tolist() for a, b in zip(c.offsets[:-1], c.offsets[1:])]
    # eval: eee (5) then ff (4) reaches 7; train: ggggg (7) reaches 5. Repeats, blocked and empty skip.
    assert split(docs['eval']) == [ids('eee'), ids('ff')] and split(docs['train']) == [ids('ggggg')]
    assert [s['input_tokens'] for s in stats] == [9, 7]
    assert (stats[0]['first_source_document'], stats[0]['last_source_document']) == (5, 6)
    assert (stats[1]['first_source_document'], stats[1]['last_source_document']) == (10, 10)
    assert (tmp_path/'eval/document_hashes.txt').read_text().split() == [digest('eee'), digest('ff')]
    assert json.loads((tmp_path/'train/selection.json').read_text())['documents'] == 1


def test_replay_must_reproduce_pretraining_and_the_reserved_corpus(tmp_path):
    a = 3 + ord('a') % 60  # 'aa' encodes to [1, a, a, 2]; 'bb' does not encode to [1, 2]
    with pytest.raises(ValueError, match='pretraining at document 1'):
        filler_pools([(tmp_path/'p', 2)], SPEC, Tokenizer(), reserved=[], consumed_prefix=[[1, a, a, 2], [1, 2]],
                     rows=stream(['aa', 'bb', 'cc', 'dd', 'ee']))
    with pytest.raises(ValueError, match='reserved'):
        filler_pools([(tmp_path/'q', 2)], SPEC, Tokenizer(), reserved=[digest('zz')], consumed_prefix=[],
                     rows=stream(['aa', 'bb', 'cc', 'dd', 'ee']))


def test_short_source_fails(tmp_path):
    with pytest.raises(ValueError, match='filler budget'):
        filler_pools([(tmp_path/'p', 100)], SPEC, Tokenizer(), reserved=[], consumed_prefix=[],
                     rows=stream(['aa', 'bb', 'cc', 'dd', 'ee']))
    with pytest.raises(ValueError, match='cursor'):
        filler_pools([(tmp_path/'q', 1)], SPEC, Tokenizer(), reserved=[], consumed_prefix=[], rows=stream(['aa']))


# Protocol: pinned to the first k-hop tranche of each model, derived from the release configs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'))
import config_400m as C  # noqa: E402

MODELS = {'ssa': 'ssa-trainable', 'transformer': 'transformer-8k', 'gdn': 'gdn'}
REFERENCES = {name: f'posttrain/khop/{m}/original' for name, m in MODELS.items()}
_derived = functools.cache(lambda id: json.dumps(C.chain(id, '/DATA')))
derived = lambda id: json.loads(_derived(id))
reference = lambda name: derived(REFERENCES[name])
ID = 'a'*64


@pytest.mark.parametrize('name', sorted(REFERENCES))
def test_stage_is_the_reference_with_only_declared_changes(name):
    from needle_task.slm.train import validate_run
    ref = reference(name); cfg = hay.make_config(ref, '/x/train', ID, wandb_name='hay-'+name)
    schedule = validate_run(cfg)
    ssa = name == 'ssa'; wrapper = 'reader_lr_ablation' if ssa else 'lr_history_match'
    assert is_matched(cfg) and schedule_fraction(cfg) == (Fraction(5, 1760) if ssa else 0)
    assert int(1760*schedule_fraction(cfg)) == (5 if ssa else 0) and schedule.steps == 1760
    expected = copy.deepcopy(ref); del expected['protocol'][wrapper]; del cfg['protocol']['khop_haystack']
    expected.update(data='/x/train', max_steps=1760, soft_fraction=5/1760 if ssa else 0.)
    expected['protocol'].update(recipe=hay.RECIPE, unique_training_examples=112640); expected['wandb']['name'] = 'hay-'+name
    assert cfg == expected
    # Effective reader LR 3e-5, warmup 20, constant LR, as in the reference.
    assert math.isclose(cfg['optimizer']['lr']*cfg['protocol']['refinement']['reader_lr_scale'], 3e-5)
    assert (cfg['optimizer']['warmup_steps'], cfg['optimizer']['min_lr_ratio']) == (20, 1.)


@pytest.mark.parametrize('change', [
    lambda c: c['optimizer'].update(lr=2e-4), lambda c: c['optimizer'].update(warmup_steps=0),
    lambda c: c.update(max_steps=1761), lambda c: c.update(soft_fraction=0.), lambda c: c.update(context=4096),
    lambda c: c['ssa_training'].update(read_ste=False), lambda c: c['protocol']['refinement'].update(reader_lr_scale=.1),
    lambda c: c['protocol'].update(family_recovery_quota=False), lambda c: c['protocol']['khop_haystack'].update(version='x'),
    lambda c: c['protocol'].update(reader_lr_ablation={})])
def test_any_other_change_is_refused(change):
    from needle_task.slm.matched_continuation import validate_config
    cfg = hay.make_config(reference('ssa'), '/x/train', ID); change(cfg)
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_only_a_first_tranche_reference_is_accepted():
    later = derived('posttrain/khop/ssa-trainable/fresh')
    with pytest.raises(ValueError, match='first k-hop tranche'):
        hay.make_config(later, '/x/train', ID)


def groups(scales):
    return SimpleNamespace(param_groups=[dict(group_name=f'{r}_{k}', lr_scale=s) for r, s in scales for k in ('decay', 'no_decay')])


def test_optimizer_scales_move_from_parent_to_reference():
    from needle_task.slm.reader_lr_ablation import optimizer_scales
    from needle_task.slm.fresh_continuation import validate_optimizer_scales
    ssa = hay.make_config(reference('ssa'), '/x/train', ID)
    opt = groups([('reader', .1), ('scorer', 1.)])
    optimizer_scales(opt, ssa, initialize=True); validate_optimizer_scales(opt, ssa)
    assert [g['lr_scale'] for g in opt.param_groups] == [.3, .3, 1., 1.]
    optimizer_scales(opt, ssa, initialize=False)
    with pytest.raises(ValueError, match='parent'):  # parent must hold its own stored scale
        optimizer_scales(groups([('reader', .3), ('scorer', 1.)]), ssa, initialize=True)
    with pytest.raises(ValueError, match='haystack'):  # a resume must already hold the stage's scale
        optimizer_scales(groups([('reader', .1), ('scorer', 1.)]), ssa, initialize=False)
    base = hay.make_config(reference('transformer'), '/x/train', ID); opt = groups([('reader', 1.)])
    optimizer_scales(opt, base, initialize=True); validate_optimizer_scales(opt, base)


def encoder():
    from needle_task.slm import symbol_encoding as module
    proof = dict(tokenizer=module.TOKENIZER, mapping={c: 100+i for i, c in enumerate(sorted(module.SYMBOLS))}, special_ids=[0, 1, 2])
    return lambda row: module.encode_row(row, proof), proof['mapping']


def plain(k, source):
    previous, last = [], {}
    for i, c in enumerate(source): previous.append(last.get(c)); last[c] = i
    indices, live = list(range(len(source))), [True]*len(source)
    for _ in range(k):
        for i, j in enumerate(indices):
            if live[i]:
                p = previous[j]; live[i] = p is not None
                if p is not None: indices[i] = p+1
    return dict(task='khop', prompt=f'^{k}{source}?=', completion=''.join(source[j] if ok else '~' for j, ok in zip(indices, live)))


def test_haystack_layout_and_paired_placements():
    encode, mapping = encoder(); rng = random.Random(0); source = 'a'
    while len(source) < 256: source += rng.choice([c for c in 'abcd' if c != source[-1]])
    rows = [plain(k, source) for k in (4, 16)]
    pool = np.arange(5000, 5000+2*7676, dtype=np.int64)
    start = list(haystack_rows(rows, encode, pool, ['start']*2, 7))
    uniform = list(haystack_rows(rows, encode, pool, ['uniform']*2, 7))
    for (ex, meta), (ux, umeta), row in zip(start, uniform, rows):
        (_, plain_meta), k = encode(row), int(row['prompt'][1:-258])
        block = [mapping[c] for c in row['prompt'][:-2]]; answer = [mapping[c] for c in row['completion']]
        f, o = umeta['haystack']['filler_tokens'], umeta['haystack']['block_offset']
        assert len(ex['input_ids']) == len(ux['input_ids']) == 8192 and f == 8192-len(block)-2-256 == 7677-len(str(k))
        assert ex['input_ids'][:len(block)] == block and meta['haystack']['block_offset'] == 0 and 0 <= o <= f
        filler = ex['input_ids'][len(block):len(block)+f]  # paired: same filler window in both sets
        assert ux['input_ids'] == filler[:o] + block + filler[o:] + [mapping['?'], mapping['=']] + answer
        assert ux['labels'] == [-100]*(8192-256) + answer and umeta['prompt_length'] == 8192-256
        assert [s['start'] for s in umeta['source_spans']] == [s['start']+o for s in plain_meta['source_spans']]
        assert all(ux['input_ids'][s['start']] == mapping[source[s['start']-o-1-len(str(k))]] for s in umeta['source_spans'])
    assert start[1][1]['haystack']['filler_start'] == 7676  # windows are consecutive, never reused
    with pytest.raises(ValueError, match='exhausted'):
        list(haystack_rows(rows, encode, pool[:10000], ['start']*2, 7))


# FROM_KHOP and CONTINUE: the same stage from a k-hop endpoint (step 880 of the model's last k-hop stage), and a
# plain 1,760-update continuation of a finished stage, each on a fresh corpus.
ENDPOINTS = {name: f'posttrain/khop/{m}/extra880' for name, m in MODELS.items()}
ID2, READER = 'b'*64, 'c'*64


def checkpoint(config, step, examples, scales):
    roles = [('reader', scales[0])] + ([('scorer', 1.)] if config['model']['architecture'] == 'ssa' else [])
    return dict(config=config, step=step, total_steps=step, examples=examples, window_rows=0, rank_states=[dict(recovery_buffer=[])],
                optimizer=dict(param_groups=groups(roles).param_groups))


@pytest.fixture
def reader_hash(monkeypatch):
    import needle_task.slm.staged_refinement as staged
    monkeypatch.setattr(staged, 'reader_hash_from_checkpoint', lambda ck: READER)


@pytest.mark.parametrize('name', sorted(REFERENCES))
def test_from_khop_is_the_stage_with_an_endpoint_parent(name, reader_hash):
    from needle_task.slm.train import validate_run
    ssa = name == 'ssa'; endpoint = derived(ENDPOINTS[name]); scale = .3 if ssa else 1.
    cfg = hay.make_from_khop_config(reference(name), checkpoint(endpoint, 880, 56320, [scale]), '/x/train2', ID2,
                                    wandb_name='from-'+name)
    first = hay.make_config(reference(name), '/x/train2', ID2, wandb_name='from-'+name)
    marker = cfg['protocol']['khop_haystack']
    assert marker.pop('version') == hay.FROM_KHOP and json.loads(marker.pop('start_config_json')) == endpoint
    assert cfg['protocol'].pop('reader_sha256') == READER
    del first['protocol']['khop_haystack']['version'], first['protocol']['reader_sha256']
    assert cfg == first  # identical recipe: warmup 20, 5 SSA soft updates, the reference's LR
    cfg = hay.make_from_khop_config(reference(name), checkpoint(endpoint, 880, 56320, [scale]), '/x/train2', ID2)
    assert schedule_fraction(cfg) == (Fraction(5, 1760) if ssa else 0) and validate_run(cfg).steps == 1760
    from needle_task.slm.reader_lr_ablation import optimizer_scales
    opt = groups([('reader', scale)] + ([('scorer', 1.)] if ssa else []))
    optimizer_scales(opt, cfg, initialize=True)  # the endpoint already stores the stage's scales
    assert [g['lr_scale'] for g in opt.param_groups] == ([.3, .3, 1., 1.] if ssa else [1., 1.])


def test_from_khop_refuses_other_parents(reader_hash):
    endpoint = derived(ENDPOINTS['ssa']); ref = reference('ssa')
    for ck in (checkpoint(endpoint, 880, 56320, [.1]),                                   # mixed-task scale
               dict(checkpoint(endpoint, 880, 56320, [.3]), examples=28160),             # not the 880-update stage
               checkpoint(dict(endpoint, max_steps=440), 440, 56320, [.3])):
        with pytest.raises(ValueError):
            hay.make_from_khop_config(ref, ck, '/x/train2', ID2)
    cfg = hay.make_from_khop_config(ref, checkpoint(endpoint, 880, 56320, [.3]), '/x/train2', ID2)
    other = derived(ENDPOINTS['gdn'])
    with pytest.raises(ValueError):  # the marker pins the endpoint's config
        hay.validate_parent(checkpoint(dict(endpoint, seed=101), 880, 56320, [.3]), cfg)
    with pytest.raises(ValueError):
        hay.make_from_khop_config(ref, checkpoint(other, 880, 56320, [1.]), '/x/train2', ID2)


@pytest.mark.parametrize('name', sorted(REFERENCES))
def test_continue_is_the_finished_stage_without_warmup_or_soft_updates(name, reader_hash):
    from needle_task.slm.train import validate_run
    ssa = name == 'ssa'; stage = hay.make_config(reference(name), '/x/train', ID, wandb_name='hay-'+name)
    cfg = hay.make_continue_config(checkpoint(stage, 1760, 112640, [.3 if ssa else 1.]), '/x/train2', ID2, wandb_name='more-'+name)
    assert validate_run(cfg).steps == 1760 and schedule_fraction(cfg) == 0
    expected = copy.deepcopy(stage); expected.update(data='/x/train2', soft_fraction=0.); expected['optimizer']['warmup_steps'] = 0
    expected['protocol'].update(soft_updates=0, reader_sha256=READER); expected['wandb']['name'] = 'more-'+name
    marker = cfg['protocol'].pop('khop_haystack'); del expected['protocol']['khop_haystack']
    assert cfg == expected and marker['version'] == hay.CONTINUE and json.loads(marker['stage_config_json']) == stage
    # Same constant learning rate as the finished stage.
    assert cfg['optimizer']['lr'] == stage['optimizer']['lr'] and cfg['optimizer']['min_lr_ratio'] == 1.


@pytest.mark.parametrize('change', [
    lambda c: c['optimizer'].update(warmup_steps=20), lambda c: c['protocol'].update(soft_updates=5),
    lambda c: c.update(soft_fraction=5/1760), lambda c: c['optimizer'].update(lr=2e-4), lambda c: c.update(max_steps=3520),
    lambda c: c.update(data='/x/train'), lambda c: c['protocol']['khop_haystack'].update(corpus_identity=ID)])
def test_continue_refuses_any_other_change(change, reader_hash):
    from needle_task.slm.matched_continuation import validate_config
    stage = hay.make_config(reference('ssa'), '/x/train', ID)
    cfg = hay.make_continue_config(checkpoint(stage, 1760, 112640, [.3]), '/x/train2', ID2); change(cfg)
    with pytest.raises(ValueError):
        validate_config(cfg)
    with pytest.raises(ValueError):  # only a finished stage, at its final update
        hay.make_continue_config(checkpoint(stage, 880, 56320, [.3]), '/x/train2', ID2)


def test_a_later_pool_continues_the_stream_after_earlier_pools(tmp_path):
    """Passing the earlier pools' document hashes after the reserved corpus re-verifies the stream up to
    their end; the new pool then takes the next fresh documents."""
    texts = ['aa', 'bb', 'cc', 'dd', 'BB ', 'eee', 'ff', 'blk', 'eee', '', 'ggggg', 'hh', 'ii', 'jjj']
    ids = lambda t: [1, *Tokenizer()([t], False)['input_ids'][0], 2]
    common = dict(consumed_prefix=[ids('aa')], blocked={digest('blk')}, batch=2)
    filler_pools([(tmp_path/'eval', 7), (tmp_path/'train', 5)], SPEC, Tokenizer(), reserved=[digest('dd')],
                 rows=stream(texts), **common)
    earlier = [h for p in ('eval', 'train') for h in (tmp_path/p/'document_hashes.txt').read_text().split()]
    stats = filler_pools([(tmp_path/'more', 5)], SPEC, Tokenizer(), reserved=[digest('dd'), *earlier], rows=stream(texts), **common)
    more = TokenCorpus(tmp_path/'more', verify=True)
    assert [more.tokens[a:b].tolist() for a, b in zip(more.offsets[:-1], more.offsets[1:])] == [ids('hh'), ids('ii')]
    assert stats[0]['first_source_document'] == 11
    with pytest.raises(ValueError, match='reserved'):  # a stream that differs before the new pool is refused
        filler_pools([(tmp_path/'bad', 5)], SPEC, Tokenizer(), reserved=[digest('dd'), *earlier[::-1]], rows=stream(texts), **common)
