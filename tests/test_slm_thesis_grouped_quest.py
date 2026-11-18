"""Grouped Quest uses the original bound/proposer/diagnostic equations."""
from argparse import Namespace
import copy
import importlib

import pytest
import torch

from experiments import quest_shadow as source
from experiments.parallel_train import _candidate_plan_at, recovery_search
from needle_task.ssa_parallel import reader_eval
from test_slm_thesis_grouped_ssa import setup, options
from needle_task.slm.thesis_grouped_ssa import GroupedSSALM


def api():
    return importlib.import_module('needle_task.slm.thesis_grouped_quest')


def capture(model, ids):
    grabs, hooks = api().install_group_qkv_hooks(model)
    try:
        with torch.no_grad(), reader_eval(model):
            output = model(ids, **options(read_ste=False))
    finally:
        for hook in hooks:
            hook.remove()
    return output, grabs


def test_single_group_bound_order_and_diagnostics_match_legacy_source():
    torch.manual_seed(14)
    cfg, reader, scorer = setup()
    model = GroupedSSALM(reader, scorer, cfg=cfg, group_ids=((0,None),), layer_groups=((0,0),(0,0)))
    ids = torch.randint(1,19,(2,24)); amask = torch.zeros_like(ids,dtype=torch.bool); amask[:,-4:] = True
    out, grabs = capture(model,ids); mem = out.memberships[0]
    actual = api().group_flush_scores(model,ids,amask,out.memberships,grabs,
                                      selected_group=0,query_coordinates='legacy_answer_positions')
    expected = source.flush_scores(reader,ids,amask,mem,grabs)
    for key in ('bound','exact','trig'):
        torch.testing.assert_close(actual[key],expected[key],atol=0,rtol=0)
    anchors = torch.tensor([21,22]); plan = _candidate_plan_at(anchors,[0,1],mem,2,1)
    settings,pf = api().quest_search(actual,Namespace(search_fallback=0),topk=2)
    assert settings.search_fallback == 1
    expected_plan = [(b,starts[expected['bound'][b,starts//2].argsort(descending=True)[:2]]) for b,starts in plan]
    assert all(b==c and torch.equal(x,y) for (b,x),(c,y) in zip(pf(plan),expected_plan))
    events = dict(searched=plan,accepted=[(b,int(starts[0]),.1) for b,starts in plan if len(starts)])
    a = dict(top1=[],auc=[],exact_auc=[],trig=[]); b=copy.deepcopy(a)
    api().join_outcomes(actual,events,a); source.join_outcomes(expected,events,b)
    assert api().epoch_metrics(a) == source.epoch_metrics(b)


def test_group_bounds_use_only_owning_heads_and_layers():
    cfg,reader,scorer = setup()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(1,0)),layer_groups=((0,1),(1,1)))
    ids=torch.ones(1,16,dtype=torch.long); mask=torch.zeros_like(ids,dtype=torch.bool); mask[:,-2:]=True
    out,grabs=capture(model,ids)
    # Group0 owns exactly layer0/head0. Poison every other captured read.
    a=api().group_flush_scores(model,ids,mask,out.memberships,grabs,
                               selected_group=0,query_coordinates='legacy_answer_positions')
    poisoned={i:q.clone() for i,q in grabs.items()}
    poisoned[0].view(1,16,3,2,8)[:,:,:,1].mul_(1000)
    poisoned[1].mul_(1000)
    b=api().group_flush_scores(model,ids,mask,out.memberships,poisoned,
                               selected_group=0,query_coordinates='legacy_answer_positions')
    for key in ('bound','exact','trig'):
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    assert a['owners'] == ((0,0),)
    other=api().group_flush_scores(model,ids,mask,out.memberships,poisoned,
                                   selected_group=1,query_coordinates='legacy_answer_positions')
    assert (other['bound'] > a['bound']).any()


def test_causal_coordinate_variant_is_explicit_and_matches_shifted_source_mask():
    cfg,reader,scorer=setup()
    model=GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids=torch.randint(1,19,(2,17)); mask=torch.zeros_like(ids,dtype=torch.bool);mask[:,12:15]=True
    out,grabs=capture(model,ids)
    actual=api().group_flush_scores(model,ids,mask,out.memberships,grabs,
                                    selected_group=0,query_coordinates='causal_prediction_rows')
    shifted=torch.zeros_like(mask);shifted[:,:-1]=mask[:,1:]
    expected=source.flush_scores(reader,ids,shifted,out.memberships[0],grabs)
    for key in ('bound','exact','trig'):
        torch.testing.assert_close(actual[key],expected[key],atol=0,rtol=0)
    legacy=api().group_flush_scores(model,ids,mask,out.memberships,grabs,
                                    selected_group=0,query_coordinates='legacy_answer_positions')
    assert not torch.equal(actual['bound'],legacy['bound'])
    with pytest.raises(ValueError,match='coordinate'):
        api().group_flush_scores(model,ids,mask,out.memberships,grabs,selected_group=0,query_coordinates='auto')


def test_topk_forces_original_complement_fallback_and_preserves_source_plan():
    from needle_task.ssa_parallel import replay
    from test_slm_thesis_grouped_recovery import args
    cfg,reader,_=setup(); ids=torch.ones(1,24,dtype=torch.long)
    mem=replay(1,12,cfg,'cpu',lambda e,k,slate:torch.zeros(1,dtype=torch.long))
    mask=torch.zeros_like(ids,dtype=torch.bool);mask[:,-2:]=True; anchor=torch.tensor([22])
    full=_candidate_plan_at(anchor,[0],mem,2,1)
    candidates=full[0][1]; assert len(candidates)>2
    # Best bound proposes first chronological candidate; only the last is a verified fix.
    qs=dict(bound=-torch.arange(12.)[None],exact=torch.zeros(1,12),trig=torch.zeros(1),C=2)
    original=args(); original.recovery_accept=.5; original.search_fallback=0
    settings,proposer=api().quest_search(qs,original,topk=1)
    assert original.search_fallback==0 and settings.search_fallback==1
    from experiments import parallel_train
    evaluated=[]
    def counterfactual(model,ids,amask,plan,C,args,device,edit_fn,rescore=None,target_ids=None,*,loss_fn=None):
        evaluated.extend(int(c) for _,cs in plan for c in cs)
        return torch.tensor([.1 if int(c)==int(candidates[-1]) else 1. for _,cs in plan for c in cs])
    from unittest.mock import patch
    ev={}
    with patch.object(parallel_train,'_counterfactual_losses',counterfactual):
        result=recovery_search(reader,ids,mask,torch.ones(1),mem,2,settings,'cpu',None,
                               anchors=anchor,propose_fn=proposer,events=ev)
    assert result[1][0][1]==int(candidates[-1])
    assert evaluated==candidates.tolist()
    assert torch.equal(ev['plan'][0][1],candidates)
    assert ev['searched'][0][1].tolist()==[int(candidates[0])]


def test_shadow_only_does_not_change_search_and_empty_masks_fail():
    cfg,reader,scorer=setup()
    model=GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids=torch.ones(1,16,dtype=torch.long);out,grabs=capture(model,ids)
    with pytest.raises(ValueError,match='query'):
        api().group_flush_scores(model,ids,torch.zeros_like(ids,dtype=torch.bool),out.memberships,grabs,
                                selected_group=0,query_coordinates='legacy_answer_positions')
    settings=Namespace(search_fallback=0)
    copied,proposer=api().quest_search(dict(bound=torch.ones(1,8),C=2),settings,topk=0)
    assert proposer is None and vars(copied)==vars(settings)


@pytest.mark.parametrize('group,coordinates', [(-1,'legacy_answer_positions'),
    (True,'legacy_answer_positions'),(0,'unspecified')])
def test_invalid_group_and_coordinate_contracts(group,coordinates):
    cfg,reader,scorer=setup()
    model=GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids=torch.ones(1,16,dtype=torch.long);mask=ids.bool();out,grabs=capture(model,ids)
    with pytest.raises(ValueError):
        api().group_flush_scores(model,ids,mask,out.memberships,grabs,
                                selected_group=group,query_coordinates=coordinates)


def test_missing_capture_and_causal_row_zero_fail_explicitly():
    cfg,reader,scorer=setup()
    model=GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids=torch.ones(1,16,dtype=torch.long);mask=ids.bool();out,grabs=capture(model,ids)
    with pytest.raises(ValueError,match='Captured'):
        api().group_flush_scores(model,ids,mask,out.memberships,{0:grabs[0]},
                                selected_group=0,query_coordinates='legacy_answer_positions')
    mask.zero_();mask[:,0]=True
    with pytest.raises(ValueError,match='query'):
        api().group_flush_scores(model,ids,mask,out.memberships,grabs,
                                selected_group=0,query_coordinates='causal_prediction_rows')
    model.reader=torch.nn.Module()
    with pytest.raises(NotImplementedError,match='pure'):
        api().install_group_qkv_hooks(model)


def test_proposer_keeps_exact_source_tie_order_and_rejects_nonchunk_coordinates():
    scores=dict(bound=torch.ones(1,12),C=2)
    args=Namespace(search_fallback=0)
    _,propose=api().quest_search(scores,args,topk=3)
    starts=torch.tensor([0,2,4,6,8])
    expected=starts[torch.ones(5).argsort(descending=True)[:3]]
    assert torch.equal(propose([(0,starts)])[0][1],expected)
    with pytest.raises(ValueError,match='chronological'):
        propose([(0,torch.tensor([1,2]))])
    with pytest.raises(ValueError,match='topk'):
        api().quest_search(scores,args,topk=True)
    with pytest.raises(ValueError,match='headless'):
        api().quest_search(scores,Namespace(head_decide=True),topk=1)


@pytest.mark.parametrize('per_head',[False,True])
@pytest.mark.parametrize('kv_dtype',['float32','bfloat16'])
def test_native_hook_contract_preserves_source_scores_and_ignores_gdn(per_head,kv_dtype):
    """Real SSA mixer in a constructor shell; no native GDN execution is claimed."""
    from types import SimpleNamespace
    from test_slm_thesis_grouped_ssa import native_constructor_shell
    from needle_task.ssa_parallel import replay
    from needle_task.slm.thesis_ssa import head_memberships
    cfg,reader,scorer=setup()
    hybrid=native_constructor_shell(cfg,reader,theta=cfg.rope_theta,dropout=cfg.dropout,bias=True)
    from needle_task.slm.config import HOLA_COMMIT
    hybrid.architecture_manifest['source_commit']=HOLA_COMMIT
    mapping=(0,1) if per_head else (0,0)
    groups=((1,0),(1,1)) if per_head else ((1,None),)
    model=GroupedSSALM(hybrid,scorer,cfg=cfg,group_ids=groups,layer_groups=(None,mapping)).eval()
    layers=hybrid.backbone.reader.model.layers
    layers[0].attn=torch.nn.Module(); layers[0].attn.qkv=torch.nn.Linear(16,48)
    mem=replay(2,8,cfg,'cpu',lambda e,k,slate:torch.tensor([0,2]))
    memberships=(mem,)*len(groups); residents=head_memberships(memberships,head_to_group=mapping)
    hidden=torch.randn(2,16,16); mixer=layers[1].attn
    mixer.attention.kv_dtype=kv_dtype
    kwargs=dict(ssa_state={1:(residents,None)},ssa_ste_centered=True)
    expected_output=mixer(hidden,**kwargs)[0]
    grabs,hooks=api().install_group_qkv_hooks(model)
    try:
        layers[0].attn.qkv(hidden*1000)
        actual_output=mixer(hidden,**kwargs)[0]
    finally:
        for hook in hooks: hook.remove()
    assert set(grabs)=={1} and not grabs[1].requires_grad
    torch.testing.assert_close(actual_output,expected_output,atol=0,rtol=0)
    ids=torch.ones(2,15,dtype=torch.long); mask=ids.bool(); mask[:,:11]=False
    for group in range(len(groups)):
        actual=api().group_flush_scores(model,ids,mask,memberships,grabs,
            selected_group=group,query_coordinates='legacy_answer_positions')
        heads=[group] if per_head else [0,1]
        selected=grabs[1].view(2,16,3,2,8)[:,:,:,heads,:].reshape(2,16,-1)
        proxy=SimpleNamespace(cfg=SimpleNamespace(chunk_size=2,n_heads=len(heads),
                              d_model=8*len(heads),rope_theta=cfg.rope_theta),
                              blocks=(SimpleNamespace(attn=mixer.attention),))
        expected=source.flush_scores(proxy,ids,mask,mem,{0:selected})
        for key in ('bound','exact','trig'):
            torch.testing.assert_close(actual[key],expected[key],atol=0,rtol=0)
        assert actual['owners']==tuple((1,h) for h in heads)
    hybrid.architecture_manifest['source_commit']='unverified'
    with pytest.raises(ValueError,match='pinned'):
        api().install_group_qkv_hooks(model)
    hybrid.architecture_manifest['source_commit']=HOLA_COMMIT
    mixer.attention.theta=123.
    with pytest.raises(ValueError,match='geometry'):
        api().group_flush_scores(model,ids,mask,memberships,grabs,
            selected_group=0,query_coordinates='legacy_answer_positions')
    # An installed mixer replaced after construction must fail before any hook is installed.
    layers[1].attn=torch.nn.Identity()
    with pytest.raises(ValueError,match='installed'):
        api().install_group_qkv_hooks(model)
