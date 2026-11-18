"""One-group recovery using the existing search, acceptance and credit unchanged.

Caller chooses which group to search and its event budget. No averaging across
groups or recovery schedule is selected. Other groups retain their trajectories.
"""
import torch

from ..ssa_parallel import reader_eval
from .thesis_grouped_ssa import GroupedSSALM


def group_task_loss(model, memberships, *, selected_group, grad_checkpoint, ste_centered,
                    replay_tile_rows=None, reader_query_tile=None, checkpoint_tiles=False):
    """Return a no-grad evaluation callback with explicit original-row ownership."""
    if (not isinstance(model,GroupedSSALM) or type(selected_group) is not int or
            not 0 <= selected_group < len(memberships) or len(memberships) != len(model.group_ids)):
        raise ValueError('Require a grouped model and one existing selected group')
    if type(grad_checkpoint) is not bool or type(ste_centered) is not bool:
        raise ValueError('Checkpoint and STE conventions must be explicit booleans')

    @torch.no_grad()
    def loss_fn(ids, targets, answer_mask, edited, owners):
        from experiments.parallel_train import per_example_answer_loss
        fixed = tuple(edited if i == selected_group else m.rows(owners)
                      for i,m in enumerate(memberships))
        with reader_eval(model):
            output = model(ids,memberships=fixed,sample_temp=0.,detach_inputs=True,read_ste=False,
                ste_centered=ste_centered,grad_checkpoint=grad_checkpoint,anneal=None,preserve_soft_bias=True,
                replay_tile_rows=replay_tile_rows,reader_query_tile=reader_query_tile,checkpoint_tiles=checkpoint_tiles,
                compute_scores=False)
            return per_example_answer_loss(output.logits,targets,answer_mask)
    return loss_fn


def recover_group(model, ids, answer_mask, output, *, selected_group, args, norm_n,
                  grad_checkpoint, ste_centered, behavior_probabilities, events,
                  target_ids=None, replay_tile_rows=None, reader_query_tile=None,
                  checkpoint_tiles=False, **search_options):
    """Return original recovery_credit's (loss,fired,recovered,reduction,true_rows).

    Only selected_group's scores receive credit. A shared trunk/table can of course
    affect other policies after optimization. norm_n is the original within-group
    example denominator; never divide by the number of groups. Args/search_options
    retain original trigger/proposal/acceptance/credit semantics and explicit budget.
    behavior_probabilities is None or this group's [B,E,slate] behavior policy.
    """
    from experiments.parallel_train import recovery_credit
    if output.log_survival is not None:
        raise ValueError('Recovery applies to the hard phase only, as in current SSA')
    if output.scores is None or output.probabilities is None:
        raise ValueError('Recovery credit requires scorer outputs')
    if type(norm_n) is not int or norm_n < 1 or args.ste_temp != model.cfg.ste_temp:
        raise ValueError('Require positive within-group normalization and matching credit temperature')
    callback = group_task_loss(model,output.memberships,selected_group=selected_group,
        grad_checkpoint=grad_checkpoint,ste_centered=ste_centered,replay_tile_rows=replay_tile_rows,
        reader_query_tile=reader_query_tile,checkpoint_tiles=checkpoint_tiles)
    mem = output.memberships[selected_group]; C = model.cfg.chunk_size
    targets = ids if target_ids is None else target_ids
    baseline = callback(ids,targets,answer_mask,mem,torch.arange(len(ids),device=ids.device))
    probabilities = output.probabilities[selected_group]
    behavior = None
    if behavior_probabilities is not None:
        if behavior_probabilities.shape != probabilities.shape:
            raise ValueError('Behavior probabilities must match selected group slate geometry')
        behavior = behavior_probabilities.permute(1,0,2)
    return recovery_credit(model,ids,answer_mask,baseline,probabilities.permute(1,0,2),
        (mem.cands*C).permute(1,0,2),C,args,ids.device,mem,norm_n=norm_n,events=events,
        sel_scores=output.scores[selected_group].permute(1,0,2),sel_d_beh=behavior,
        target_ids=targets,loss_fn=callback,**search_options)
