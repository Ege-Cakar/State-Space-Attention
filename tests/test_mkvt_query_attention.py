"""Character pairing, causal attention math, realistic-scale controls and durable resume."""
from dataclasses import replace
import math
import random
import shlex
import types

import pytest
import torch
import torch.utils.checkpoint
from needle_task import train
from needle_task.attention_controls import attention_state, norm_softmax_attention
from needle_task.config import DataConfig
from needle_task.data import NeedleDataset, Tokenizer, answer_sources
from needle_task.mkvt_pairing import PairedQueryDataset, PairBatchSampler
from needle_task.resume import loader_gen_state, set_loader_gen_state
from needle_task.transformer import TransformerConfig, TransformerLM
from test_training_compatibility import ROOT, exact, run, scientific_state
from test_mkvt_rescue import short_task
from test_transformer_cosine import PREFIX
from test_wandb_journal import trainer


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


@pytest.fixture
def cfg(tmp_path):
    corpus = tmp_path / 'stories.txt'
    corpus.write_text('<|endoftext|>'.join(('A quiet story with numbers 12 and 34. ' * 100) + str(i) for i in range(30)))
    return DataConfig(task='lm_vt', context_length=128, num_pairs=2, num_triggered=2,
                      key_length=3, value_length=2, chain_length=1, alias_query='name',
                      train_examples=200, val_examples=8, text_path=str(corpus), lm_min_doc_chars=1024)


@pytest.mark.parametrize('length,pairs,eligible', [(128,2,2),(256,4,4),(512,8,4),
    (512,8,8),(1024,16,4),(1024,24,4),(1024,8,8),(1024,16,16)])
def test_pair_labels_sources_placement_and_budget(cfg, length, pairs, eligible):
    c = replace(cfg, context_length=length, num_pairs=pairs, num_triggered=eligible)
    tok = Tokenizer(c); original = NeedleDataset(c, 'train', tok); paired = PairedQueryDataset(c, 'train', tok)
    assert tok.vocab_size == 97 and len(paired) == len(original)
    for epoch in (0, 1, 9):
        if epoch: original.refresh(epoch); paired.refresh(epoch)
        for group in range(len(paired) // 2):
            a, b = paired[2*group], paired[2*group+1]
            exact({k:v for k,v in a.items() if k != 'paired_different'}, original[group])
            end = a['answer_start'] - 5
            assert a['sequence'][:end] == b['sequence'][:end]
            assert a['paired_different'] == b['paired_different'] == (a['answer'] != b['answer'])
            for item in (a, b):
                assert len(item['input_ids']) == length and item['answer_mask'].sum() == 2
                prefix = item['sequence'][:item['answer_start']]
                query = prefix[-4:-1]
                bindings = list(paired.pattern.finditer(prefix[:-5]))
                selected = next(m for m in bindings if m[1] == query)
                assert query.startswith('a') and selected[2] == item['answer']
                # Independent input-only lookup validates every supervised/source character.
                for target, source in answer_sources(item):
                    assert item['input_ids'][target] == item['input_ids'][source]
                doc_len = end - sum(m.end()-m.start() for m in bindings)
                injected_before = sum(m.end()-m.start() for m in bindings if m.start() < selected.start())
                assert doc_len - (selected.start()-injected_before) > 17
                assert item['needle_spans'] == ((selected.start(), selected.end()-selected.start()),)


def test_fallback_grouping_shuffle_refresh_and_validation(cfg):
    train.load_torch(); tok = Tokenizer(cfg)
    paired = PairedQueryDataset(cfg, 'train', tok)
    different = [paired[2*i]['paired_different'] for i in range(len(paired)//2)]
    assert any(different) and not all(different)
    loader = train.make_loader(paired, tok.pad_id, 6, True, 3)
    state = loader_gen_state(loader)
    batches = list(loader)
    set_loader_gen_state(loader, state)
    exact(batches, list(loader))
    assert sum(len(b['answers']) for b in batches) == len(paired)
    for b in batches:
        assert len(b['answers']) % 2 == 0
        for i in range(0, len(b['answers']), 2):
            assert b['sequences'][i][:-8] == b['sequences'][i+1][:-8]
    assert sum(b['paired_different_count'] for b in batches) == 2*sum(different)
    before = paired[0]['sequence']; paired.refresh(2)
    assert paired[0]['sequence'] != before
    for overrides in ({}, {'task':'lm_text', 'context_length':256, 'lm_split_docs':True}):
        a, av, _ = train.stage_loaders(cfg, overrides, 1, tok, 6, 4, False)
        b, bv, _ = train.stage_loaders(cfg, overrides, 1, tok, 6, 4, True)
        exact(list(av), list(bv))
        if overrides: exact(list(a), list(b))  # Warmup data/order also unchanged.
    for size, batch in ((3,2),(4,3),(4,1)):
        with pytest.raises(ValueError): PairBatchSampler(size,batch,torch.Generator())
    with pytest.raises(ValueError): PairedQueryDataset(cfg,'val',tok)


def reference_norm(q, k, v):
    result = []
    for i in range(q.size(-2)):
        scores = (q[...,i:i+1,:] @ k[...,:i+1,:].transpose(-2,-1))
        tau = math.sqrt(q.size(-1)) if i == 0 else scores.std(-1,keepdim=True).clamp(1e-6,math.sqrt(q.size(-1)))
        result.append((scores/tau).softmax(-1) @ v[...,:i+1,:])
    return torch.cat(result,-2)


@pytest.mark.parametrize('scale', [.03, 1., 20.])
def test_norm_reference_values_and_gradients(scale):
    torch.manual_seed(2)
    tensors = [(torch.randn(2,2,5,4,dtype=torch.float64)*scale).requires_grad_() for _ in range(3)]
    actual = norm_softmax_attention(*tensors); expected = reference_norm(*tensors)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    weights = torch.randn_like(actual)
    for x,y in zip(torch.autograd.grad((actual*weights).sum(),tensors),
                   torch.autograd.grad((expected*weights).sum(),tensors)):
        torch.testing.assert_close(x,y,rtol=1e-10,atol=1e-10)
    if scale == 1:
        assert torch.autograd.gradcheck(norm_softmax_attention, tuple(tensors), fast_mode=True)


@pytest.mark.parametrize('dtype', [torch.float32,torch.float64,torch.bfloat16])
def test_norm_causality_constant_scores_one_key_and_dropout(dtype):
    torch.manual_seed(3)
    q,k,v = [torch.randn(1,2,7,4,dtype=dtype).requires_grad_() for _ in range(3)]
    a = norm_softmax_attention(q,k,v)
    changed = [t.detach().clone() for t in (q,k,v)]
    for t in changed: t[...,4:,:] += 100
    exact(a[...,:4,:], norm_softmax_attention(*changed)[...,:4,:])
    for x in torch.autograd.grad(a[...,:4,:].sum(), (q,k,v)):
        assert torch.count_nonzero(x[...,4:,:]) == 0
    for n in (1,5):
        xs = [torch.ones(1,1,n,4,dtype=dtype,requires_grad=True) for _ in range(3)]
        y = norm_softmax_attention(*xs); y.sum().backward()
        assert torch.isfinite(y).all() and all(torch.isfinite(x.grad).all() for x in xs)
    torch.manual_seed(9); a=norm_softmax_attention(q,k,v,.1)
    torch.manual_seed(9); b=norm_softmax_attention(q,k,v,.1)
    exact(a,b)
    assert not torch.equal(a,norm_softmax_attention(q,k,v))


@pytest.mark.parametrize('mode,multiplier', [('standard',1.),('norm_softmax',1.),('standard',24.)])
def test_actual_19m_model_checkpointing_causality_and_updates(mode,multiplier):
    torch.manual_seed(7)
    cfg = TransformerConfig(97,n_layers=6,d_model=512,n_heads=8,d_ff=1376,
                            attention_mode=mode,attention_multiplier=multiplier,dropout=.1)
    model=TransformerLM(cfg)
    assert sum(p.numel() for p in model.parameters()) == 19_028_992
    ids=torch.randint(1,97,(1,1024))
    saved=[]
    for checkpoint in (False,True):
        model.zero_grad(set_to_none=True); torch.manual_seed(123)
        out=model(ids,grad_checkpoint=checkpoint)
        train.causal_answer_loss(out,ids,torch.ones_like(ids,dtype=torch.bool)).backward()
        if not checkpoint: saved=[p.grad.clone() for p in model.parameters()]; expected=out.detach()
        else:
            exact(out.detach(),expected)
            for p,g in zip(model.parameters(),saved): exact(p.grad,g)
    model.eval()
    with torch.no_grad():
        a=model(ids[:,:64]); altered=ids[:,:64].clone(); altered[:,32:]=2
        exact(a[:,:32],model(altered)[:,:32])
        for p in model.parameters(): p.add_(p.grad,alpha=-1e-4); assert torch.isfinite(p).all()


@pytest.mark.parametrize('attention', ['standard','norm_softmax','heat'])
@pytest.mark.parametrize('paired', [False,True])
def test_exact_training_resume_across_language_and_task_stages(tmp_path,attention,paired):
    data=short_task(tmp_path)
    extra=f'--attention-control {attention} --attention-warmup-epochs 3 --dropout .1 --grad-checkpoint'
    if paired: extra+=' --mkvt-paired-queries'
    full=run(ROOT,PREFIX,data,extra,tmp_path/'full',stop=11)
    run(ROOT,PREFIX,data,extra,tmp_path/'resume',stop=3)
    middle=run(ROOT,PREFIX,data,extra,tmp_path/'resume',stop=5)
    from needle_task.model import build_model
    args=types.SimpleNamespace(**middle['args'])
    loaded=build_model(pad_id=0,**train.model_config(args,97))
    loaded.load_state_dict(middle['model_state_dict'])
    assert all((b.attn.attention_mode,b.attn.attention_multiplier)==attention_state(args)
               for b in loaded.blocks)
    exact(loaded.state_dict(),middle['model_state_dict'])
    resumed=run(ROOT,PREFIX,data,extra,tmp_path/'resume',stop=11)
    exact(scientific_state(full),scientific_state(resumed))
    final=run(ROOT,PREFIX,data,extra,tmp_path/'resume',stop=0)
    exact(full['model_state_dict'],final['model_state_dict'])
    if attention!='standard': assert final['args']['attention_epoch']==11


@pytest.mark.parametrize('trainer', ['tx'], indirect=True)
@pytest.mark.parametrize('attention', ['norm_softmax','heat'])
def test_pairing_and_attention_metrics_are_durable_before_wandb(trainer,tmp_path,attention):
    _,launch,cloud,dest=trainer
    flags=shlex.split(short_task(tmp_path)+f' --mkvt-paired-queries --attention-control {attention} --attention-warmup-epochs 3')
    with pytest.raises(SystemExit): launch(*flags,'--exit-after-epoch','5')
    launch(*flags)
    history=[r for r in cloud.rows if 'epoch' in r]
    assert len(history)==11 and all('train/attention_multiplier' in r for r in history)
    assert all('train/paired_different_fraction' not in r for r in history[:3])
    assert all(0<=r['train/paired_different_fraction']<=1 for r in history[3:])
    assert torch.load(dest/'check.resume.pt',weights_only=False)['done']
