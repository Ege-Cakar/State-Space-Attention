"""Test helpers shared by several test files."""
import torch

from needle_task.ssa import SSAConfig
from needle_task.ssa_semi import build_semi_model
from needle_task.slm.thesis_conditioned_scorer import ConditionedTokenScorer, ConditioningConfig
from needle_task.slm.thesis_grouped_ssa import GroupedSSALM


def model(*, window=1, ema=0., per_head=True, positions=False, chunk=2, memory=2, bias=True, norm=True,
          kv_dtype='float32'):
    """A tiny grouped SSA model in eval mode."""
    torch.manual_seed(71)
    cfg = SSAConfig(vocab_size=23,d_model=16,n_heads=2,n_layers=2,d_ff=24,
        dropout=0.,chunk_size=chunk,mem_chunks=memory,window_chunks=window,
        score_norm=norm,score_ema=ema,seg_bias=bias,kv_dtype=kv_dtype)
    reader,base = build_semi_model(**vars(cfg),scorer_dim=8,scorer_layers=1,
                                 scorer_pos_feats=positions)
    with torch.no_grad():
        reader.seg.normal_(0,.2)
    scorer = ConditionedTokenScorer(base,ConditioningConfig(
        layer_ids=(0,1),head_ids=(0,1),injection='cls',table_mode='joint',init_std=.2))
    ids = ((0,0),(0,1),(1,0),(1,1)) if per_head else ((0,None),(1,None))
    groups = ((0,1),(2,3)) if per_head else ((0,0),(1,1))
    return GroupedSSALM(reader,scorer,cfg=cfg,group_ids=ids,layer_groups=groups).eval()
