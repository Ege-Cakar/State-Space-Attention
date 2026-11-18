"""Pinned Zoology outputs, causal label/gradient contracts, metrics, and recovery transport."""
import hashlib
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments')]
from needle_task.config import DataConfig, max_example_len, split_sizes
from needle_task.data import (Tokenizer, NeedleDataset, answer_targets, answer_sources,
                              collate_examples, needle_queries)
from needle_task.mqar import generate_mqar, query_evaluation
from needle_task.train import causal_answer_loss, answer_counts, evaluate_teacher_forced, load_torch
load_torch()
from grpo_train import per_example_answer_loss
from token_train import needle_chunk_retention, recovery_item, stash_recovery


def cfg(**kw):
    return DataConfig(**(dict(task='mqar', mqar_protocol='zoology', mqar_vocab_size=128,
        context_length=32, mqar_pairs=4, train_examples=8, val_examples=3) | kw))


def sha(x):
    return hashlib.sha256(x.numpy().astype('<i8').tobytes()).hexdigest()


@pytest.mark.parametrize('record', json.loads((ROOT / 'tests/fixtures/mqar_zoology.json').read_text())['records'])
def test_pinned_original_outputs(record):
    k = record['kwargs']
    x, y, mask, _ = generate_mqar(k['vocab_size'], k['num_examples'], k['input_seq_len'],
        k['num_kv_pairs'], k['seed'], random_filler=k['random_non_queries'])
    official_labels = torch.full_like(x, -100)
    official_labels[:, :-1] = torch.where(mask[:, 1:], y[:, 1:], -100)
    assert sha(x) == record['inputs_sha256']
    assert sha(official_labels) == record['labels_sha256']


@pytest.mark.parametrize('length,pairs', [(8,2), (32,1), (64,4), (128,8), (256,16), (512,64)])
def test_layout_and_causal_supervision(length, pairs):
    x, y, mask, queries = generate_mqar(8192, 5, length, pairs, 2)
    assert x.shape == y.shape == mask.shape == (5, length)
    assert (mask.sum(1) == pairs).all() and not mask[:, :2*pairs].any()
    assert (x[mask] == 0).all() and (y[mask] >= 4096).all()
    assert torch.equal(x[~mask], y[~mask])
    for b in range(5):
        keys, values = x[b, :2*pairs:2], x[b, 1:2*pairs:2]
        assert len(keys.unique()) == len(values.unique()) == pairs
        assert ((keys > 0) & (keys < 4096)).all() and (values >= 4096).all()
        assert torch.equal(x[b, queries[b]], keys)
        assert torch.equal(y[b, queries[b] + 1], values)
        assert len(queries[b].unique()) == pairs
        assert not (queries[b] % 2).any()
        assert (queries[b] > torch.arange(pairs) * 2 + 1).all()
    torch.manual_seed(1)
    logits = torch.randn(5, length, 8192, requires_grad=True)
    official = torch.full_like(x, -100)
    official[:, :-1] = torch.where(mask[:, 1:], y[:, 1:], -100)
    expected = F.cross_entropy(logits.flatten(0, 1), official.flatten(), ignore_index=-100)
    actual = causal_answer_loss(logits, y, mask)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(per_example_answer_loss(logits, y, mask).mean(), expected)
    ga, gb = [torch.autograd.grad(loss, logits, retain_graph=True)[0] for loss in (actual, expected)]
    torch.testing.assert_close(ga, gb)
    assert not ga[official == -100].any()
    assert (ga[official != -100].norm(dim=-1) > 0).all()


def test_dataset_sizes_rng_cache_and_metadata():
    c = cfg(); tok = Tokenizer(c)
    assert tok.vocab_size == 128 and tok.encode([0, 127, 1]) == [0, 127, 1]
    assert tok.decode([0, 127, 1]) == (0, 127, 1) and max_example_len(c) == 32
    assert split_sizes(100000, c.split_ratios, 3000)['val'] == 3000
    assert split_sizes(8, c.split_ratios) == {'train':8, 'val':1, 'test':1}
    for filler in (False, True):
        torch.manual_seed(99); np.random.seed(99); random.seed(99)
        expected = torch.rand(3), np.random.rand(3), random.random()
        torch.manual_seed(99); np.random.seed(99); random.seed(99)
        ds = NeedleDataset(replace(c, mqar_random_filler=filler), 'train', tok)
        actual = torch.rand(3), np.random.rand(3), random.random()
        assert torch.equal(expected[0], actual[0]) and np.array_equal(expected[1], actual[1]) and expected[2] == actual[2]
        assert len(ds) == 8
        for item in (ds[0], ds[7]):
            for a, s in answer_sources(item):
                assert item['target_ids'][a] == item['input_ids'][s]
                assert item['input_ids'][a-1] == item['input_ids'][s-1]
            assert [a for a, _, _ in needle_queries(item)] == sorted(item['answer_mask'].nonzero().flatten().tolist())
        old = ds[0]['input_ids'].clone()
        assert torch.equal(old, ds[0]['input_ids'])
        ds.refresh(1); assert not torch.equal(old, ds[0]['input_ids'])
    val = NeedleDataset(c, 'val', tok)
    assert len(val) == 3
    assert not torch.equal(val[0]['input_ids'], NeedleDataset(c, 'train', tok)[0]['input_ids'])
    with pytest.raises(ValueError): val.refresh(1)
    with pytest.raises(ValueError): NeedleDataset(replace(c, context_length=(32,64)), 'train', tok)
    for args in ((32,1,32,4,0), (128,1,31,4,0), (128,1,32,9,0), (128,-1,32,4,0)):
        with pytest.raises(ValueError): generate_mqar(*args)
    with pytest.raises(ValueError): split_sizes(8, c.split_ratios, -1)


def test_collation_and_legacy_alias():
    c = cfg(); tok = Tokenizer(c)
    items = [NeedleDataset(replace(c, context_length=n), 'train', tok)[0] for n in (16,32)]
    batch = collate_examples(items, 0)
    assert torch.equal(batch['target_ids'][0, :16], items[0]['target_ids'])
    assert not batch['answer_mask'][0, 16:].any() and not batch['target_ids'][0, 16:].any()
    assert answer_targets(batch, batch['input_ids']) is batch['target_ids']
    legacy = {k:v for k,v in items[0].items() if k != 'target_ids'}
    assert answer_targets({}, batch['input_ids']) is batch['input_ids']
    with pytest.raises(ValueError): collate_examples([items[0], legacy], 0)


def test_query_metrics_and_retention_at_each_read():
    c = cfg(); tok = Tokenizer(c); ds = NeedleDataset(c, 'val', tok)
    class Lookup(torch.nn.Module):
        def forward(self, ids):
            logits = torch.zeros(*ids.shape, tok.vocab_size)
            for b, row in enumerate(ids):
                lookup = dict(zip(row[:8:2].tolist(), row[1:8:2].tolist()))
                for q in range(8, row.numel(), 2):
                    logits[b, q, lookup.get(int(row[q]), 0)] = 10
            return logits
    model = Lookup()
    batches = [collate_examples([ds[i] for i in range(len(ds))], 0)]
    val = evaluate_teacher_forced(model, batches, 'cpu', None, 1, 1, False)
    assert val['token_acc'] == val['exact'] == 1
    stats = {}
    assert query_evaluation(ds, len(ds), 'cpu', lambda ids, _: model(ids), stats, 2) == 1
    assert stats['pos_hit'] == stats['pos_n'] == 12
    # Source 0 is available at the first query and lost by the second.
    item = dict(answer_start=5, needle_spans=((0,2),), needle_query_spans=((5,0,2),(13,0,2)))
    mem = SimpleNamespace(residents=torch.tensor([[[0],[0],[0],[2]]]), valid=torch.ones(4,1,dtype=torch.bool))
    got = needle_chunk_retention([item], mem, 4, 0)
    assert got == dict(chunk_recall=.5, all_available=0., required_chunks=2)
    del item['needle_query_spans']
    assert needle_chunk_retention([item], mem, 4, 0)['all_available'] == 1


def test_recovery_row_and_counterfactual_target_transport(monkeypatch):
    import parallel_train as pt
    x = torch.arange(24).reshape(3,8); targets = x + 100
    mask = torch.ones_like(x, dtype=torch.bool)
    args = SimpleNamespace(trigger_mode='rank', recovery_max=2, recovery_frac=.125, recovery_trigger=0, search_rows=2)
    buf=[]; stash_recovery(buf, x, mask, [0,1,2], torch.tensor([.2,.8,.4]), args, targets)
    assert len(buf[0]) == 5 and buf[0][2] == [1,2]
    assert torch.equal(buf[0][4], targets[[1,2]])
    assert len(recovery_item(x,mask,[])) == 3
    owners = torch.tensor([2,0,2,1])
    def tiles(*a):
        for rows in owners.split(2):
            yield rows, torch.zeros_like(rows), x[rows], mask[rows], None
    monkeypatch.setattr(pt, '_counterfactual_tiles', tiles)
    monkeypatch.setattr(pt, 'forward_parallel', lambda model, inputs, mem: inputs)
    seen=[]
    def loss(inputs, labels, masks):
        seen.append((inputs.clone(), labels.clone()))
        return labels.float().mean(1)
    monkeypatch.setattr(pt, 'per_example_answer_loss', loss)
    model = SimpleNamespace(cfg=SimpleNamespace(dropout=0.0))
    actual=pt._counterfactual_losses(model,x,mask,[],4,args,'cpu',None,target_ids=targets)
    assert torch.equal(actual, targets[owners].float().mean(1))
    for inputs, labels in seen: assert torch.equal(inputs+100, labels)


@pytest.mark.parametrize('arm', ['transformer','gdn','hola'])
def test_actual_optimizer_step_matches_query_only_reference(arm):
    import copy
    from needle_task.model import build_model
    from needle_task.gdn import build_gdn_model
    from needle_task.train import train_epoch
    c=cfg(); ds=NeedleDataset(c,'train',Tokenizer(c))
    batch=collate_examples([ds[0],ds[1]],0)
    torch.manual_seed(4)
    kw=dict(vocab_size=128,pad_id=0,n_layers=1,d_model=32,n_heads=1,d_ff=64,dropout=0.)
    model=build_model(**kw) if arm=='transformer' else build_gdn_model(**kw,
        gdn_evict='betae' if arm=='hola' else 'none', gdn_cache_w=4, gdn_block=4)
    reference=copy.deepcopy(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    refopt=torch.optim.AdamW(reference.parameters(),lr=.001,weight_decay=.01)
    ids, targets, mask=[batch[k] for k in ('input_ids','target_ids','answer_mask')]
    logits=reference(ids)
    labels=torch.full_like(ids,-100)
    labels[:,:-1]=torch.where(mask[:,1:],targets[:,1:],-100)
    loss=F.cross_entropy(logits.flatten(0,1),labels.flatten(),ignore_index=-100)
    loss.backward(); torch.nn.utils.clip_grad_norm_(reference.parameters(),1.); refopt.step()
    measured,steps,_=train_epoch(model,[batch],opt,'cpu',0,None,0,1,1,False,grad_clip=1.)
    assert steps==1 and abs(measured-loss.item())<1e-5
    for a,b in zip(model.parameters(),reference.parameters()):
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-7)


def test_deferred_labels_survive_variable_length_padding(monkeypatch):
    import token_train as tt
    from needle_task.ssa_semi import build_semi_model
    c=cfg(); tok=Tokenizer(c)
    items=[NeedleDataset(replace(c,context_length=n),'train',tok)[0] for n in (16,32)]
    expected=collate_examples(items,0)
    model,scorer=build_semi_model(vocab_size=128,n_layers=1,d_model=32,n_heads=2,d_ff=64,
        dropout=0.,chunk_size=4,mem_chunks=2,window_chunks=1,scorer_dim=16,scorer_layers=1)
    buf=[recovery_item(i['input_ids'][None],i['answer_mask'][None],[i['needle_spans']],
                       target_ids=i['target_ids'][None]) for i in items]
    args=SimpleNamespace(grad_checkpoint=False,accept_horizon=4,search_topk=0,search_first=0,
                         search_spread=0,recovery_trigger=1.,head_decide=False)
    seen=[]
    def credit(reader,ids,mask,baseline,*a,**kw):
        seen.append(True)
        assert torch.equal(ids,expected['input_ids'])
        assert torch.equal(kw['target_ids'],expected['target_ids'])
        assert not mask[0,16:].any()
        logits=tt.token_step(reader,scorer,ids)[0]
        torch.testing.assert_close(baseline,per_example_answer_loss(logits,kw['target_ids'],mask))
        return logits.new_zeros(()),0,0,0.,0
    monkeypatch.setattr(tt,'recovery_credit',credit)
    tt.flush_recovery(model,scorer,buf,args,4,torch.device('cpu'),2)
    assert seen==[True] and not buf
