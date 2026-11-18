"""Tiled replay must preserve shared-trunk scores, feature/weight gradients and RNG."""
import copy

import pytest
import torch

from needle_task.ssa import SSAConfig
from needle_task.ssa_parallel import TokenScorer, batched_scorer, standardize_scores
from needle_task.slm.thesis_conditioned_scorer import (
    ConditioningConfig, ConditionedTokenScorer, replay_group_batch, sweep_group_batch,
)


def fixture(*, window=1, delay=0, pos=False, ema=0., mode='additive'):
    cfg=SSAConfig(vocab_size=23,d_model=16,n_heads=2,n_layers=1,d_ff=24,dropout=0.,
                  chunk_size=2,mem_chunks=3,window_chunks=window,evict_delay=delay,
                  score_norm=bool(ema),score_ema=ema)
    scorer=ConditionedTokenScorer(TokenScorer(cfg,dim=8,layers=2,age_gain=.1,pos_feats=pos),
        ConditioningConfig((3,7),(0,1),'cls',mode,.1))
    return cfg,scorer,((3,None),(3,0),(7,1))


@pytest.mark.parametrize('shared,checkpoint,pos,window,delay,ema,mode',[
    (True,True,False,1,0,0.,'additive'),
    (True,False,True,2,1,.4,'joint'),
    (False,True,True,0,0,.9,'additive'),
])
def test_tiled_scores_and_all_gradients_match_dense_source(shared,checkpoint,pos,window,delay,ema,mode):
    torch.manual_seed(303)
    cfg,scorer,ids=fixture(window=window,delay=delay,pos=pos,ema=ema,mode=mode)
    reference=copy.deepcopy(scorer);shape=(3,10,2,16)
    x=torch.randn(shape if shared else (len(ids),*shape),requires_grad=True)
    other=x.detach().clone().requires_grad_()
    grouped=x[None].expand(len(ids),-1,-1,-1,-1) if shared else x
    refgroup=other[None].expand_as(grouped) if shared else other
    memberships=sweep_group_batch(scorer,grouped,cfg,group_ids=ids,sample_temp=0.)
    expected=torch.stack([batched_scorer(reference.for_group(*g),refgroup[i],m,cfg)
                          for i,(g,m) in enumerate(zip(ids,memberships))])
    actual=replay_group_batch(scorer,x,memberships,cfg,group_ids=ids,detach_inputs=False,
                              tile_rows=4,checkpoint_tiles=checkpoint)
    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
    # Exercise the existing optional normalization after replay, without changing it.
    if cfg.score_norm:actual,expected=standardize_scores(actual),standardize_scores(expected)
    probe=torch.linspace(-.7,.9,actual.numel()).reshape_as(actual)
    (actual*probe).sum().backward();(expected*probe).sum().backward()
    torch.testing.assert_close(x.grad,other.grad,rtol=8e-4,atol=3e-5)
    for (name,p),(name2,q) in zip(scorer.named_parameters(),reference.named_parameters()):
        assert name==name2
        if p.grad is None or q.grad is None:assert p.grad is q.grad is None
        else:torch.testing.assert_close(p.grad,q.grad,rtol=8e-4,atol=3e-5,msg=name)
    assert scorer.layer_conditions is None or (scorer.layer_conditions.grad.abs().sum(-1)>0).all()


def test_checkpoint_recomputation_keeps_tile_bound_and_shared_input_storage(monkeypatch):
    cfg,scorer,ids=fixture();x=torch.randn(3,10,2,16,requires_grad=True)
    memberships=sweep_group_batch(scorer,x[None].expand(len(ids),-1,-1,-1,-1),cfg,group_ids=ids,sample_temp=0.)
    seen=[];saved=[]
    hook=scorer.register_forward_pre_hook(lambda m,args:seen.append(args[0].size(0)))
    def pack(t):saved.append((tuple(t.shape),t.untyped_storage().data_ptr()));return t
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        out=replay_group_batch(scorer,x,memberships,cfg,group_ids=ids,detach_inputs=False,
                               tile_rows=4,checkpoint_tiles=True)
    forward_calls=len(seen);out.square().sum().backward();hook.remove()
    assert seen and max(seen)<=4 and len(seen)>forward_calls
    # Gathered feature/attention activations are not retained between tile forwards.
    assert all(len(shape)<=3 or (shape==tuple(x.shape) and ptr==x.untyped_storage().data_ptr())
               for shape,ptr in saved)


def test_shared_raw_embedding_weights_receive_the_same_accumulated_gradient():
    torch.manual_seed(911);cfg,scorer,ids=fixture()
    embedding=torch.nn.Embedding(cfg.vocab_size,cfg.d_model)
    other=copy.deepcopy(embedding);reference=copy.deepcopy(scorer)
    tokens=torch.randint(cfg.vocab_size,(2,16))
    x=embedding(tokens).view(2,8,2,16);y=other(tokens).view_as(x)
    memberships=sweep_group_batch(scorer,x[None].expand(len(ids),-1,-1,-1,-1),cfg,group_ids=ids,sample_temp=0.)
    actual=replay_group_batch(scorer,x,memberships,cfg,group_ids=ids,detach_inputs=False,
                              tile_rows=3,checkpoint_tiles=True)
    expected=replay_group_batch(reference,y,memberships,cfg,group_ids=ids,detach_inputs=False)
    actual.square().sum().backward();expected.square().sum().backward()
    assert embedding.weight.grad.abs().sum()>0
    torch.testing.assert_close(embedding.weight.grad,other.weight.grad,rtol=3e-4,atol=1e-5)


def test_resumed_rng_scores_next_sample_and_checkpoint_gradients_match():
    torch.manual_seed(501);cfg,scorer,ids=fixture(ema=.5)
    x=torch.randn(2,8,2,16,requires_grad=True);grouped=x[None].expand(len(ids),-1,-1,-1,-1)
    initial=torch.get_rng_state().clone();state=copy.deepcopy(scorer.state_dict())
    def run(m,tiled):
        memberships=sweep_group_batch(m,grouped,cfg,group_ids=ids,sample_temp=.3)
        before=torch.get_rng_state().clone()
        out=replay_group_batch(m,x,memberships,cfg,group_ids=ids,detach_inputs=False,
            **(dict(tile_rows=3,checkpoint_tiles=True) if tiled else {}))
        out.square().sum().backward()
        assert torch.equal(before,torch.get_rng_state())
        after=sweep_group_batch(m,grouped,cfg,group_ids=ids,sample_temp=.3)
        return out.detach(),[a.decisions for a in after],torch.get_rng_state().clone()
    expected=run(scorer,False)
    restored=copy.deepcopy(scorer);restored.load_state_dict(state);restored.zero_grad(set_to_none=True)
    torch.set_rng_state(initial);actual=run(restored,True)
    torch.testing.assert_close(actual[0],expected[0],rtol=2e-5,atol=2e-6)
    assert all(torch.equal(a,b) for a,b in zip(actual[1],expected[1]))
    assert torch.equal(actual[2],expected[2])
    for p,q in zip(scorer.parameters(),restored.parameters()):
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=5e-4,atol=2e-5)


@pytest.mark.parametrize('chunks',[2,8])
def test_empty_and_detached_replay_and_invalid_execution_flags(chunks):
    cfg,scorer,ids=fixture(delay=1);x=torch.randn(2,chunks,2,16,requires_grad=True)
    ms=sweep_group_batch(scorer,x[None].expand(len(ids),-1,-1,-1,-1),cfg,group_ids=ids,sample_temp=0.)
    out=replay_group_batch(scorer,x,ms,cfg,group_ids=ids,detach_inputs=True,tile_rows=1,checkpoint_tiles=True)
    assert out.shape==(len(ids),2,ms[0].E,cfg.mem_chunks-cfg.evict_delay+1)
    if ms[0].E:assert torch.autograd.grad(out.sum(),x,allow_unused=True)[0] is None
    for flags in (dict(tile_rows=0),dict(tile_rows=True),dict(checkpoint_tiles=True),dict(tile_rows=3,checkpoint_tiles=1)):
        with pytest.raises(ValueError,match='tile|checkpoint'):
            replay_group_batch(scorer,x,ms,cfg,group_ids=ids,detach_inputs=False,**flags)
