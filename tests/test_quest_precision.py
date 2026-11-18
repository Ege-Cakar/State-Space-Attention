"""Quest scores keys at projection precision, before storage rounding, as the recorded 3M runs did."""
from argparse import Namespace

import pytest
import torch

from experiments.quest_shadow import flush_scores
from needle_task.ssa import SSAConfig, apply_rope, rope_tables
from needle_task.ssa_parallel import replay
from needle_task.ssa_semi import build_semi_model
from needle_task.slm.thesis_conditioned_scorer import ConditionedTokenScorer, ConditioningConfig
from needle_task.slm.thesis_grouped_ssa import GroupedSSALM
from needle_task.slm.thesis_grouped_quest import group_flush_scores, quest_search


def fixture(dtype, grouped):
    cfg = SSAConfig(vocab_size=19,d_model=2,n_heads=1,n_layers=1,d_ff=4,
                    dropout=0.,chunk_size=8,mem_chunks=1,window_chunks=1,
                    seg_bias=False,kv_dtype=dtype)
    reader,base = build_semi_model(**vars(cfg),scorer_dim=8,scorer_layers=1)
    C,T = cfg.chunk_size,24
    ids = torch.ones(1,T*C,dtype=torch.long)
    mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-1] = True
    mem = replay(1,T,cfg,'cpu',lambda e,k,slate: torch.zeros(1,dtype=torch.long))
    cos,sin = rope_tables(torch.arange(T*C),2,cfg.rope_theta,torch.float32)
    raw = torch.zeros(1,T*C,3,1,2)
    def inverse(vector,pos):
        return apply_rope(torch.tensor(vector),cos[pos],-sin[pos])
    raw[0,-1,0,0] = inverse([1.,0.],T*C-1)
    raw[0,0,1,0] = torch.tensor([1.0038,0.])
    raw[0,C,1,0] = inverse([1.0037,0.],C)
    # Fifteen clear winners place chunks 0 and 1 at the production top-16 cutoff.
    for chunk in range(2,17):
        raw[0,chunk*C,1,0] = inverse([10.+chunk,0.],chunk*C)
    grabs = {0:raw.reshape(1,T*C,6)}
    if grouped:
        scorer = ConditionedTokenScorer(base,ConditioningConfig((0,),(),'cls','additive',.02))
        model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,),))
        scores = group_flush_scores(model,ids,mask,(mem,),grabs,selected_group=0,
                                    query_coordinates='legacy_answer_positions')
    else:
        scores = flush_scores(reader,ids,mask,mem,grabs)
    # Independent recount: Q and K both unrounded (BF16 storage would round chunk 0's key below chunk 1's).
    q = apply_rope(raw[0,-1,0,0],cos[-1],sin[-1])
    k = apply_rope(raw[0,:,1,0],cos,sin).view(T,C,2)
    exact = (k*q).sum(-1).amax(-1)
    bound = torch.maximum(q*k.amin(1),q*k.amax(1)).sum(-1)
    return scores,exact,bound


@pytest.mark.parametrize('grouped',[False,True])
@pytest.mark.parametrize('dtype',['float32','bfloat16'])
def test_projection_precision_recount_and_top16_cutoff(dtype,grouped):
    scores,exact,bound = fixture(dtype,grouped)
    torch.testing.assert_close(scores['exact'][0],exact,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(scores['bound'][0],bound,atol=1e-6,rtol=1e-6)
    _,proposer = quest_search(scores,Namespace(),topk=16)
    chosen = proposer([(0,torch.arange(17)*8)])[0][1].tolist()
    assert 0 in chosen and 8 not in chosen

