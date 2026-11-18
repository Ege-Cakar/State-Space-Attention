"""Execution tiling must preserve dense hard/soft SSA values and all gradients."""
import copy

import pytest
import torch

from needle_task.slm.thesis_ssa import fixed_membership_attention
from needle_task.slm.thesis_grouped_ssa import soft_group_attention


def fixture():
    torch.manual_seed(841)
    B,H,L,D,C,M,W = 2,2,17,8,2,2,1
    residents = torch.full((B,H,9,M),-1,dtype=torch.long)
    for b in range(B):
        for h in range(H):
            for t in range(9):
                eligible = list(range(max(0,t-W)))
                chosen = eligible[:M] if (b+h)%2 else eligible[-M:]
                residents[b,h,t,:len(chosen)] = torch.tensor(chosen)
    tensors = [torch.randn(B,H,L,D,dtype=torch.float64) for _ in range(3)]
    return tensors+[torch.randn(M,H,D,dtype=torch.float64),torch.ones(B,H,9,M,dtype=torch.float64)],residents


@pytest.mark.parametrize('soft',[False,True])
@pytest.mark.parametrize('tile',[1,4,16,99])
@pytest.mark.parametrize('centered',[False,True])
def test_reader_tiling_matches_dense_outputs_and_inputs_bias_weights_gradients(soft,tile,centered):
    data,residents = fixture()
    if soft:
        data[-1] = -torch.rand(2,2,9,9,dtype=torch.float64)
    a = [x.clone().requires_grad_() for x in data]
    b = [x.clone().requires_grad_() for x in data]
    def run(xs,**execution):
        q,k,v,bias,w = xs
        if soft:
            return soft_group_attention(q,k,v,residents,w,chunk_size=2,rope_theta=10000.,
                                        segment_bias=bias,dropout_p=0.,**execution)
        return fixed_membership_attention(q,k,v,residents,chunk_size=2,window_chunks=1,
            rope_theta=10000.,segment_bias=bias,read_weights=w,ste_centered=centered,
            dropout_p=0.,**execution)
    expected = run(a); actual = run(b,query_tile_size=tile,checkpoint_tiles=True)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    probe = torch.randn_like(expected)
    (expected*probe).sum().backward(); (actual*probe).sum().backward()
    for x,y in zip(a,b):
        torch.testing.assert_close(y.grad,x.grad,atol=2e-12,rtol=1e-9)


@pytest.mark.parametrize('soft',[False,True])
def test_nonzero_dropout_retains_dense_rng_and_gradients(soft):
    tensors,residents = fixture(); q,k,v,bias,w = tensors
    def run(**kw):
        if soft:
            return soft_group_attention(q,k,v,residents,torch.zeros(2,2,9,9,dtype=q.dtype),
                chunk_size=2,rope_theta=10000.,segment_bias=bias,dropout_p=.2,**kw)
        return fixed_membership_attention(q,k,v,residents,chunk_size=2,window_chunks=1,
            rope_theta=10000.,segment_bias=bias,read_weights=w,ste_centered=True,dropout_p=.2,**kw)
    torch.manual_seed(74); expected = run(); state = torch.get_rng_state()
    torch.manual_seed(74); actual = run(query_tile_size=4,checkpoint_tiles=True)
    assert torch.equal(actual,expected) and torch.equal(torch.get_rng_state(),state)


@pytest.mark.parametrize('soft',[False,True])
def test_complete_grouped_model_tiled_parameter_gradients(soft):
    from helpers import model
    from test_slm_thesis_grouped_ssa import options
    a = model().train(); b = copy.deepcopy(a)
    ids = torch.randint(1,23,(2,23))
    kw = options(anneal=(.5,1.,0.,1.,None,False) if soft else None,grad_checkpoint=True)
    expected = a(ids,**kw)
    actual = b(ids,**kw,replay_tile_rows=7,reader_query_tile=4,checkpoint_tiles=True)
    torch.testing.assert_close(actual.logits,expected.logits,atol=2e-6,rtol=3e-5)
    probe = torch.randn_like(expected.logits)
    (expected.logits*probe).sum().backward(); (actual.logits*probe).sum().backward()
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name == other
        if p.grad is None or q.grad is None:
            assert p.grad is q.grad is None
        else:
            torch.testing.assert_close(q.grad,p.grad,atol=8e-5,rtol=5e-3,msg=name)
