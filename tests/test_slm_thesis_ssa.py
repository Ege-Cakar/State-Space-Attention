"""Current SSA hard-reader parity and independent membership plumbing on CPU."""
import copy
import importlib.util

import pytest
import torch
from torch import nn

from needle_task.ssa import SSAConfig, SSABackbone
from needle_task.ssa_parallel import forward_parallel, replay, sweep_decisions, TokenScorer


def api():
    assert importlib.util.find_spec('needle_task.slm.thesis_ssa'), 'SSA integration primitives are missing'
    from needle_task.slm import thesis_ssa
    return thesis_ssa


def reader():
    cfg = SSAConfig(vocab_size=19, d_model=16, n_heads=2, n_layers=1, d_ff=24,
                    dropout=0., chunk_size=2, mem_chunks=2, window_chunks=1,
                    max_seq_len=24, seg_bias=True)
    model = SSABackbone(cfg)
    model.apply(model._init)
    with torch.no_grad():
        model.seg.normal_(0, .1)
    return model


def membership(batch, chunks, cfg, victim=0):
    return replay(batch, chunks, cfg, 'cpu',
                  lambda e,k,ids: torch.full((batch,), victim, dtype=torch.long))


@pytest.mark.parametrize('centered', [False, True])
def test_shared_reader_values_and_gradients_match_current_ssa(centered):
    torch.manual_seed(72)
    a = reader(); b = copy.deepcopy(a); cfg = a.cfg
    ids = torch.randint(0, cfg.vocab_size, (2, 13))
    mem = membership(2,7,cfg)
    wa = torch.ones(2,7,2, requires_grad=True)
    wb = wa.detach().clone().requires_grad_()
    expected = forward_parallel(a, ids, mem, ste_w=wa, ste_centered=centered, use_flex=False)
    t = api()
    mixed = t.NativeSSAMixer(b.blocks[0].attn, layer_idx=3, chunk_size=2,
                            window_chunks=1, segment_bias=b.seg)
    x = b.tok(ids); block = b.blocks[0]
    residents = t.head_memberships((mem,), head_to_group=(0,0))
    y, _, _ = mixed(block.n1(x), ssa_state={3:(residents, wb[:,None].expand(-1,2,-1,-1))},
                    ssa_ste_centered=centered)
    x = x+y; x = x+block.ffn(block.n2(x))
    actual = torch.nn.functional.linear(b.norm(x), b.tok.weight)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    probe = torch.randn_like(actual)
    (actual*probe).sum().backward(); (expected*probe).sum().backward()
    torch.testing.assert_close(wa.grad, wb.grad, atol=2e-6, rtol=5e-5)
    for (name,p),(other,q) in zip(a.named_parameters(), b.named_parameters()):
        assert name == other
        torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=5e-4, msg=name)


def test_independent_head_membership_changes_only_that_head_read():
    t = api(); cfg = reader().cfg
    first, second = membership(1,7,cfg), membership(1,7,cfg,2)
    distinct = t.head_memberships((first,second), head_to_group=(0,1))
    shared = t.head_memberships((first,), head_to_group=(0,0))
    q = torch.zeros(1,2,14,8); k = q.clone()
    v = torch.arange(14.).view(1,1,14,1).expand_as(q)
    args = dict(chunk_size=2,window_chunks=1,rope_theta=10000.,segment_bias=None,
                read_weights=None,ste_centered=False,dropout_p=0.)
    result = t.fixed_membership_attention(q,k,v,distinct,**args)
    baseline = t.fixed_membership_attention(q,k,v,shared,**args)
    torch.testing.assert_close(result[:,0],baseline[:,0])
    assert not torch.equal(result[:,1],baseline[:,1])


def test_fixed_membership_reader_is_causal():
    t = api(); cfg = reader().cfg
    mem = membership(1,7,cfg)
    residents = t.head_memberships((mem,),head_to_group=(0,0))
    q,k,v = [torch.randn(1,2,14,8) for _ in range(3)]
    args = dict(chunk_size=2,window_chunks=1,rope_theta=10000.,segment_bias=None,
                read_weights=None,ste_centered=False,dropout_p=0.)
    before = t.fixed_membership_attention(q,k,v,residents,**args)
    for x in (q,k,v):
        x[:,:,9:] += 50*torch.randn_like(x[:,:,9:])
    after = t.fixed_membership_attention(q,k,v,residents,**args)
    torch.testing.assert_close(before[:,:,:9],after[:,:,:9])
    invalid = residents.clone(); invalid[:,:,4,0] = 6
    with pytest.raises(ValueError,match='past'):
        t.fixed_membership_attention(q,k,v,invalid,**args)


def test_group_sweeps_reuse_existing_semantics_and_require_caller_scorers():
    t = api(); cfg = reader().cfg
    scorers = (TokenScorer(cfg,dim=8,layers=1), TokenScorer(cfg,dim=8,layers=1))
    features = torch.randn(2,7,2,16,requires_grad=True)
    groups = t.sweep_groups(scorers,(features,features),(cfg,cfg),sample_temp=0.)
    for scorer,group in zip(scorers,groups):
        reference = sweep_decisions(scorer,features,7,cfg)
        assert torch.equal(group.decisions,reference.decisions)
    assert not groups[0].residents.requires_grad
    with pytest.raises(ValueError):
        t.sweep_groups(scorers,(features,),(cfg,cfg),sample_temp=0.)
    with pytest.raises(ValueError):
        t.head_memberships(groups,head_to_group=(0,2))


def test_native_mixer_rejects_streaming_and_missing_membership():
    t = api(); b = reader()
    mixer = t.NativeSSAMixer(b.blocks[0].attn,layer_idx=0,chunk_size=2,window_chunks=1,segment_bias=b.seg)
    x = torch.randn(1,4,16)
    with pytest.raises(ValueError):
        mixer(x,ssa_state={},ssa_ste_centered=False)
    with pytest.raises(ValueError):
        mixer(x,ssa_state={},ssa_ste_centered=False,use_cache=True)


def test_shared_deterministic_scorer_has_identical_trajectories():
    t = api(); cfg = reader().cfg
    scorer = TokenScorer(cfg,dim=8,layers=1)
    features = torch.randn(1,7,2,16)
    a,b = t.sweep_groups((scorer,scorer),(features,features),(cfg,cfg),sample_temp=0.)
    assert torch.equal(a.residents,b.residents)
    scorer.blocks[0]['attn'].p = .1
    with pytest.raises(ValueError,match='dropout'):
        t.sweep_groups((scorer,),(features,),(cfg,),sample_temp=0.)


def test_hard_reader_rejects_duplicate_residents_and_nonhard_weights():
    t = api(); cfg = reader().cfg
    residents = t.head_memberships((membership(1,7,cfg),),head_to_group=(0,0))
    q = torch.randn(1,2,14,8)
    args = dict(chunk_size=2,window_chunks=1,rope_theta=10000.,segment_bias=None,
                read_weights=None,ste_centered=False,dropout_p=0.)
    duplicate = residents.clone(); duplicate[:,:,5,1] = duplicate[:,:,5,0]
    with pytest.raises(ValueError,match='Duplicate'):
        t.fixed_membership_attention(q,q,q,duplicate,**args)
    with pytest.raises(ValueError,match='forward value one'):
        t.fixed_membership_attention(q,q,q,residents,**(args|dict(read_weights=torch.zeros_like(residents))))


def test_explicit_hybrid_layout_requires_exact_full_attention_placeholders():
    t = api(); b = reader()
    mixer = t.NativeSSAMixer(b.blocks[0].attn,layer_idx=1,chunk_size=2,window_chunks=1,segment_bias=b.seg)
    t.validate_hybrid_layout(('gdn','ssa'),{1:mixer},hidden_size=16,placeholder_layers=(1,))
    for layout,mixers,width,places in [
        (('gdn','ssa'),{1:mixer},32,(1,)),
        (('ssa','gdn'),{0:mixer},16,(0,)),
        (('gdn','ssa'),{},16,(1,)),
        (('gdn','ssa'),{1:mixer},16,(0,)),
        (('gdn','full'),{1:mixer},16,(1,))]:
        with pytest.raises(ValueError):
            t.validate_hybrid_layout(layout,mixers,hidden_size=width,placeholder_layers=places)
    with pytest.raises(TypeError,match='ThesisBackboneLM'):
        t.install_native_ssa(b,layer_types=('gdn','ssa'),mixers={1:mixer})
