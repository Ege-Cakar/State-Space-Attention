"""Original search/credit with one edited group and fixed other trajectories."""
from argparse import Namespace
from dataclasses import replace
import importlib.util

import pytest
import torch

from experiments import parallel_train as source
from needle_task.ssa_parallel import forward_parallel, reader_eval
from needle_task.slm.thesis_grouped_ssa import GroupedSSALM
from test_slm_thesis_grouped_ssa import setup, options


def args():
    return Namespace(recovery_trigger=0.,recovery_accept=1.02,recovery_max=8,
                     search_rows=2,credit_step='both',credit_advantage='relative',
                     credit_occ_norm=False,ste_temp=1.,rank_weight=0.)


def api():
    assert importlib.util.find_spec('needle_task.slm.thesis_grouped_recovery'), 'Grouped recovery missing'
    from needle_task.slm import thesis_grouped_recovery
    return thesis_grouped_recovery


@pytest.mark.parametrize('dropout',[0.,.1])
def test_optional_loss_callback_preserves_existing_search_and_row_ownership(dropout):
    torch.manual_seed(18)
    cfg,reader,scorer = setup()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids = torch.randint(1,19,(3,20)); targets = ids.roll(2,1)
    mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-3:] = True
    out = model(ids,**options()); mem = out.memberships[0]
    reader.cfg = replace(cfg,dropout=dropout)
    probs = out.probabilities[0].permute(1,0,2); starts = (mem.cands*2).permute(1,0,2)
    edit = source.mask_edit_fn(reader,mem,probs,starts)
    baseline = source.per_example_answer_loss(forward_parallel(reader,ids,mem),targets,mask).detach()
    calls = []
    def loss_fn(rows_ids,rows_targets,rows_mask,rows_mem,owners):
        assert torch.equal(rows_ids,ids[owners]) and torch.equal(rows_targets,targets[owners])
        calls.append(owners.clone())
        return source.per_example_answer_loss(forward_parallel(reader,rows_ids,rows_mem),rows_targets,rows_mask)
    expected = source.recovery_search(reader,ids,mask,baseline,mem,2,args(),ids.device,edit,target_ids=targets)
    actual = source.recovery_search(reader,ids,mask,baseline,mem,2,args(),ids.device,edit,
                                    target_ids=targets,loss_fn=loss_fn)
    assert actual == expected and calls and any(len(c) <= 2 for c in calls)
    assert all(len(c) <= (3 if dropout else 2) for c in calls)
    assert reader.training


def test_single_group_recovery_matches_original_credit_and_gradients():
    torch.manual_seed(4)
    t = api(); cfg,reader,scorer = setup(); settings = args()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids = torch.randint(1,19,(2,20)); mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-3:] = True
    out = model(ids,**options()); mem = out.memberships[0]
    events = {}
    actual = t.recover_group(model,ids,mask,out,selected_group=0,args=settings,norm_n=2,
        grad_checkpoint=False,ste_centered=True,behavior_probabilities=None,events=events)
    base = source.per_example_answer_loss(forward_parallel(reader,ids,mem),ids,mask).detach()
    scores = out.scores[0].detach().clone().requires_grad_()
    sd = (-scores/cfg.ste_temp).softmax(-1).permute(1,0,2)
    other_events = {}
    expected = source.recovery_credit(reader,ids,mask,base,sd,(mem.cands*2).permute(1,0,2),2,
        settings,ids.device,mem,norm_n=2,events=other_events,sel_scores=scores.permute(1,0,2))
    torch.testing.assert_close(actual[0],expected[0],atol=2e-6,rtol=2e-5)
    assert actual[1:3] == expected[1:3] and actual[2] > 0
    assert [(b,c) for b,c,_ in events['accepted']] == [(b,c) for b,c,_ in other_events['accepted']]
    grad, = torch.autograd.grad(actual[0],out.scores)
    other, = torch.autograd.grad(expected[0],scores)
    torch.testing.assert_close(grad[0],other,atol=2e-6,rtol=2e-5)


def test_selected_group_credit_has_no_other_group_score_gradient(monkeypatch):
    torch.manual_seed(4)
    t = api(); cfg,reader,scorer = setup()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(0,1),(1,None)),
                         layer_groups=((0,1),(2,2)))
    ids = torch.randint(1,19,(2,20)); mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-3:] = True
    out = model(ids,**options()); out.scores.retain_grad()
    from needle_task.slm import thesis_grouped_ssa
    def forbidden(*args,**kwargs):
        raise AssertionError('Baseline/candidate reads must not replay any scorer')
    monkeypatch.setattr(thesis_grouped_ssa,'replay_group_batch',forbidden)
    result = t.recover_group(model,ids,mask,out,selected_group=1,args=args(),norm_n=2,
        grad_checkpoint=False,ste_centered=True,behavior_probabilities=None,events={})
    assert result[2] > 0
    result[0].backward()
    assert out.scores.grad[1].abs().sum() > 0
    assert out.scores.grad[[0,2]].abs().sum() == 0
    assert scorer.base.inp.weight.grad.abs().sum() > 0


def test_reader_only_output_cannot_supply_recovery_credit():
    t = api(); cfg,reader,scorer = setup()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids = torch.ones(1,12,dtype=torch.long)
    with torch.no_grad():
        mem = model(ids,**options()).memberships
        out = model(ids,memberships=mem,compute_scores=False,**options(read_ste=False))
    with pytest.raises(ValueError,match='scorer outputs'):
        t.recover_group(model,ids,ids.bool(),out,selected_group=0,args=args(),norm_n=1,
            grad_checkpoint=False,ste_centered=True,behavior_probabilities=None,events={})


def test_counterfactual_callback_slices_other_groups_by_source_rows():
    from needle_task.ssa_parallel import replay
    t = api(); cfg,reader,scorer = setup()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(0,1)),layer_groups=((0,1),(0,1)))
    ids = torch.randint(1,19,(3,20)); mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-3:] = True
    mem = replay(3,10,cfg,'cpu',lambda e,k,slate: torch.arange(3))
    original = (mem,mem)
    callback = t.group_task_loss(model,original,selected_group=1,grad_checkpoint=False,ste_centered=True)
    rows = torch.tensor([2,0,2,1]); edited = replay(4,10,cfg,'cpu',lambda e,k,slate: torch.zeros(4,dtype=torch.long))
    actual = callback(ids[rows],ids[rows],mask[rows],edited,rows)
    with reader_eval(model),torch.no_grad():
        out = model(ids[rows],memberships=(mem.rows(rows),edited),**options(read_ste=False,detach_inputs=True))
        expected = source.per_example_answer_loss(out.logits,ids[rows],mask[rows])
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert model.training


def test_recovery_rejects_soft_output():
    t = api(); cfg,reader,scorer = setup()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids = torch.ones(1,12,dtype=torch.long)
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    with pytest.raises(ValueError,match='hard'):
        t.recover_group(model,ids,ids.bool(),out,selected_group=0,args=args(),norm_n=1,
            grad_checkpoint=False,ste_centered=True,behavior_probabilities=None,events={})
