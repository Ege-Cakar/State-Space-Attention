"""Shared-trunk conditioning parity, batching, gradients and checkpoint identity."""
import copy
import importlib.util
from dataclasses import replace

import pytest
import torch

from needle_task.ssa import SSAConfig
from needle_task.ssa_parallel import TokenScorer, batched_scorer, sweep_decisions
from needle_task.slm.thesis_ssa import sweep_groups


def api():
    assert importlib.util.find_spec('needle_task.slm.thesis_conditioned_scorer'), 'Conditioned scorer is missing'
    from needle_task.slm import thesis_conditioned_scorer
    return thesis_conditioned_scorer


def setup(injection, *, layers=2, init_std=0.):
    cfg = SSAConfig(vocab_size=23,d_model=16,n_heads=2,n_layers=1,d_ff=24,
                    dropout=0.,chunk_size=2,mem_chunks=2,window_chunks=1,score_norm=False)
    base = TokenScorer(cfg,dim=8,layers=layers,age_gain=.1,pos_feats=True)
    spec = api().ConditioningConfig(layer_ids=(3,7),head_ids=(0,1),
                                    injection=injection,init_std=init_std,table_mode='additive')
    return cfg,base,api().ConditionedTokenScorer(base,spec)


@pytest.mark.parametrize('injection',['cls'])
def test_zero_conditioning_matches_scores_and_base_input_gradients(injection):
    torch.manual_seed(110)
    _,base,conditioned = setup(injection)
    reference = copy.deepcopy(base)
    inputs = [torch.randn(2,n,2,16,requires_grad=True) for n in (2,1,1)]
    other = [x.detach().clone().requires_grad_() for x in inputs]
    positions = torch.randn(2,3)
    expected = reference(*inputs,slate_pos=positions)
    actual = conditioned(*other,group_ids=((3,None),(7,1)),slate_pos=positions)
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    probe = torch.randn_like(actual)
    (actual*probe).sum().backward(); (expected*probe).sum().backward()
    for p,q in zip(reference.parameters(),base.parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)
    for x,y in zip(inputs,other):
        torch.testing.assert_close(x.grad,y.grad,atol=0,rtol=0)
    assert conditioned.layer_conditions.grad.abs().sum() > 0
    assert conditioned.head_conditions.grad[1].abs().sum() > 0
    assert conditioned.head_conditions.grad[0].abs().sum() == 0


@pytest.mark.parametrize('injection',['cls'])
def test_group_batch_matches_individual_calls_and_accumulates_gradients(injection):
    torch.manual_seed(23)
    _,_,batched = setup(injection,init_std=.2)
    sequential = copy.deepcopy(batched)
    data = [torch.randn(3,2,n,2,16) for n in (2,1,1)]
    groups = ((3,None),(3,0),(7,1)); positions = torch.randn(3,2,3)
    actual = batched.forward_groups(*data,group_ids=groups,slate_pos=positions)
    expected = torch.stack([sequential(*(x[i] for x in data),group_ids=(g,)*2,slate_pos=positions[i])
                            for i,g in enumerate(groups)])
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    probe = torch.randn_like(actual)
    (actual*probe).sum().backward(); (expected*probe).sum().backward()
    for (name,p),(other,q) in zip(batched.named_parameters(),sequential.named_parameters()):
        assert name == other
        torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=2e-4,msg=name)


def test_views_reuse_the_single_trunk_and_existing_sweep_replay():
    cfg,base,scorer = setup('cls',init_std=.1)
    views = (scorer.for_group(3,None),scorer.for_group(7,1))
    features = torch.randn(2,8,2,16,requires_grad=True)
    assert scorer.base is base and not tuple(views[0].parameters())
    groups = sweep_groups(views,(features,features),(cfg,cfg),sample_temp=0.)
    for view,mem in zip(views,groups):
        expected = sweep_decisions(view,features,8,cfg)
        assert torch.equal(mem.decisions,expected.decisions)
        scores = batched_scorer(view,features,mem,cfg)
        scores.square().sum().backward(retain_graph=True)
    assert scorer.layer_conditions.grad.abs().sum() > 0
    assert base.inp.weight.grad.abs().sum() > 0
    counts = scorer.parameter_count()
    assert counts['shared_trunk'] == sum(p.numel() for p in base.parameters())
    assert counts['conditioning'] == 4*8
    assert counts['total'] == sum(p.numel() for p in scorer.parameters())


def test_checkpoint_mapping_is_explicit_and_base_registered_once():
    _,base,scorer = setup('cls',init_std=.1)
    state = scorer.state_dict()
    assert set(k for k in state if k.startswith('base.')) == {'base.'+k for k in base.state_dict()}
    restored = copy.deepcopy(scorer)
    restored.load_state_dict(state)
    restored.config = api().ConditioningConfig(layer_ids=(7,3),head_ids=(0,1),injection='cls',init_std=.1,table_mode='additive')
    with pytest.raises(RuntimeError,match='conditioning'):
        restored.load_state_dict(state)


def test_unresolved_or_invalid_condition_contracts_fail():
    t = api()
    with pytest.raises(TypeError):
        t.ConditioningConfig(layer_ids=(3,),head_ids=())
    for kwargs in [dict(injection='extra_token'),dict(layer_ids=(3,3)),dict(init_std=-1),dict(head_ids=(None,))]:
        values = dict(layer_ids=(3,),head_ids=(),injection='cls',init_std=0.,table_mode='additive')|kwargs
        with pytest.raises(ValueError):
            t.ConditioningConfig(**values)
    _,_,scorer = setup('cls')
    with pytest.raises(ValueError):
        scorer.for_group(1,0)


def test_cls_condition_can_reverse_rankings_with_one_shared_trunk():
    cfg,base,scorer = setup('cls',layers=1)
    with torch.no_grad():
        base.cls.zero_(); base.seg.weight.zero_(); base.age_gain.zero_()
        base.seg.weight[:3,0] = torch.tensor([1.,-1.,.5])
        base.blocks[0]['attn'].out.weight.zero_()
        ffn = base.blocks[0]['ffn']
        for w in (ffn.w1,ffn.w2,ffn.w3):
            w.weight.zero_()
        ffn.w1.weight[0,0] = 1; ffn.w3.weight[0,1] = 1; ffn.w2.weight[2,0] = 1
        base.head.weight.zero_(); base.head.weight[0,2] = 1
        scorer.layer_conditions[0,1] = 1; scorer.layer_conditions[1,1] = -1
    inputs = [torch.zeros(2,n,2,16) for n in (2,1,1)]
    scores = scorer(*inputs,group_ids=((3,None),(7,None)))
    assert scores.argmin(-1).tolist() == [1,0]
    groups = api().sweep_group_batch(scorer,torch.zeros(2,1,8,2,16),cfg,
                                    group_ids=((3,None),(7,None)),sample_temp=0.)
    assert not torch.equal(groups[0].decisions,groups[1].decisions)


def test_joint_tables_have_independent_group_rows_and_zero_parity():
    t = api(); _,base,_ = setup('cls')
    config = t.ConditioningConfig(layer_ids=(3,7),head_ids=(0,1),injection='cls',table_mode='joint',init_std=0.)
    scorer = t.ConditionedTokenScorer(base,config)
    inputs = [torch.randn(2,n,2,16) for n in (2,1,1)]
    expected = base(*inputs)
    actual = scorer(*inputs,group_ids=((3,None),(7,1)))
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    actual.square().sum().backward()
    assert scorer.parameter_count()['conditioning'] == 2*3*8
    assert scorer.group_conditions.grad[[0,5]].abs().sum() > 0
    assert scorer.group_conditions.grad[[1,2,3,4]].abs().sum() == 0


def test_batched_group_sweeps_and_replay_match_existing_pergroup_calls():
    t = api(); cfg,_,scorer = setup('cls',init_std=.1)
    ids = ((3,None),(7,1)); features = torch.randn(2,2,8,2,16,requires_grad=True)
    groups = t.sweep_group_batch(scorer,features,cfg,group_ids=ids,sample_temp=0.)
    scores = t.replay_group_batch(scorer,features,groups,cfg,group_ids=ids,detach_inputs=False)
    for i,g in enumerate(ids):
        view = scorer.for_group(*g)
        expected = sweep_decisions(view,features[i],8,cfg)
        assert torch.equal(groups[i].residents,expected.residents)
        torch.testing.assert_close(scores[i],batched_scorer(view,features[i],expected,cfg),atol=2e-6,rtol=1e-5)
    scores.square().sum().backward()
    assert features.grad.abs().sum() > 0
    detached = t.replay_group_batch(scorer,features,groups,cfg,group_ids=ids,detach_inputs=True)
    assert torch.autograd.grad(detached.sum(),features,allow_unused=True)[0] is None


@pytest.mark.parametrize('chunks',[2,8])
def test_delayed_replay_uses_live_slate_width_even_without_decisions(chunks):
    t = api(); cfg,_,scorer = setup('cls')
    cfg = replace(cfg,evict_delay=1)
    ids = ((3,None),(7,1)); features = torch.randn(2,2,chunks,2,16)
    groups = t.sweep_group_batch(scorer,features,cfg,group_ids=ids,sample_temp=0.)
    scores = t.replay_group_batch(scorer,features,groups,cfg,group_ids=ids,detach_inputs=True)
    assert scores.shape == (2,2,max(chunks-2,0),2)
    if groups[0].E:
        expected = batched_scorer(scorer.for_group(*ids[0]),features[0],groups[0],cfg)
        torch.testing.assert_close(scores[0],expected,atol=2e-6,rtol=1e-5)


@pytest.mark.parametrize('chunks',[2,8])
def test_replay_rejects_membership_from_different_window(chunks):
    t = api(); cfg,_,scorer = setup('cls')
    ids = ((3,None),(7,1)); features = torch.randn(2,2,chunks,2,16)
    groups = t.sweep_group_batch(scorer,features,cfg,group_ids=ids,sample_temp=0.)
    with pytest.raises(ValueError,match='geometry'):
        t.replay_group_batch(scorer,features,groups,replace(cfg,window_chunks=0),
                             group_ids=ids,detach_inputs=True)


@pytest.mark.parametrize('field',['residents','valid','cands','keep','decisions'])
def test_replay_rejects_inconsistent_trajectory_fields(field):
    t = api(); cfg,_,scorer = setup('cls')
    ids = ((3,None),(7,1)); features = torch.randn(2,2,8,2,16)
    groups = list(t.sweep_group_batch(scorer,features,cfg,group_ids=ids,sample_temp=0.))
    value = getattr(groups[0],field).clone()
    value.flatten()[0] = not value.flatten()[0] if field == 'valid' else 999
    groups[0] = replace(groups[0],**{field:value})
    with pytest.raises(ValueError,match='geometry'):
        t.replay_group_batch(scorer,features,groups,cfg,group_ids=ids,detach_inputs=True)
