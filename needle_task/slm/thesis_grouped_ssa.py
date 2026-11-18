"""Grouped SSA task gradients with explicit execution tiles, not a deployment cache.

One owner registers the reader and shared CLS-conditioned scorer. Geometry and
group placement are explicit. Recovery loss, schedules and optimizer are external.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..ssa import SSAConfig, SSABackbone, apply_rope, rope_tables
from ..ssa_parallel import standardize_scores, ste_weights
from .thesis_conditioned_scorer import ConditionedTokenScorer, replay_group_batch, sweep_group_batch, validate_group_memberships
from .thesis_ssa import NativeSSAHybrid, NativeSSAMixer, fixed_membership_attention, head_memberships, validate_attention_tiling


@dataclass
class GroupedOutput:
    logits: torch.Tensor
    memberships: tuple
    scores: torch.Tensor | None      # [groups,batch,decisions,slate]; None for explicit reader-only reads
    probabilities: torch.Tensor | None
    log_survival: torch.Tensor | None  # [groups,batch,query_chunk,key_chunk]
    reader_query_tile: int | None = None
    checkpoint_tiles: bool = False


def soft_group_attention(q, k, v, residents, logw, *, chunk_size, rope_theta,
                         segment_bias, dropout_p, query_tile_size=None, checkpoint_tiles=False):
    """Current forward_annealed mask/slot-bias equations with a head axis added."""
    B,H,L,D = q.shape; T = (L+chunk_size-1)//chunk_size
    if q.shape != k.shape or q.shape != v.shape or logw.shape != (B,H,T,T):
        raise ValueError('Soft group Q/K/V and per-head chunk bias shapes disagree')
    validate_attention_tiling(query_tile_size,checkpoint_tiles)
    if segment_bias is not None and (residents.shape[:3] != (B,H,T) or
            segment_bias.shape != (residents.shape[-1],H,D)):
        raise ValueError('Resident/segment-bias shapes disagree with soft group read')
    cos,sin = rope_tables(torch.arange(L,device=q.device),D,rope_theta,q.dtype)
    q,k = apply_rope(q,cos,sin),apply_rope(k,cos,sin)
    if query_tile_size is not None and dropout_p == 0:
        positions = torch.arange(L,device=q.device)
        def tile(q,k,v,logw,seg,start,stop):
            rows = positions[start:stop]; chunks = rows//chunk_size
            mask = logw.index_select(2,chunks).repeat_interleave(chunk_size,-1)[...,:L].to(q.dtype)
            mask = mask.masked_fill(positions[None] > rows[:,None],torch.finfo(q.dtype).min)
            if seg is not None:
                ids = residents.index_select(2,chunks)
                bias = torch.einsum('bhld,mhd->bhlm',q[:,:,start:stop],seg)/D**.5
                by_chunk = bias.new_zeros(B,H,stop-start,T).scatter_add(-1,ids.clamp_min(0),bias.masked_fill(ids < 0,0))
                mask = mask+by_chunk.repeat_interleave(chunk_size,-1)[...,:L]
            return F.scaled_dot_product_attention(q[:,:,start:stop],k,v,attn_mask=mask,dropout_p=0.)
        def run(start):
            inputs = (q,k,v,logw,segment_bias,start,min(start+query_tile_size,L))
            return checkpoint(tile,*inputs,use_reentrant=False) if checkpoint_tiles and torch.is_grad_enabled() else tile(*inputs)
        return torch.cat([run(start) for start in range(0,L,query_tile_size)],2)
    mask = logw.repeat_interleave(chunk_size,-2).repeat_interleave(chunk_size,-1)[...,:L,:L].to(q.dtype)
    causal = torch.ones(L,L,device=q.device,dtype=torch.bool).triu(1)
    mask = mask.masked_fill(causal,torch.finfo(q.dtype).min)
    if segment_bias is not None:
        ids = residents.repeat_interleave(chunk_size,2)[:,:,:L]
        bias = torch.einsum('bhld,mhd->bhlm',q,segment_bias)/D**.5
        bias = bias.masked_fill(ids < 0,0)
        by_chunk = bias.new_zeros(B,H,L,T).scatter_add(-1,ids.clamp_min(0),bias)
        mask = mask+by_chunk.repeat_interleave(chunk_size,-1)[...,:L]
    return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=dropout_p)


def _mix(attention, x, residents, weights, logw, cfg, segment_bias, centered, dropout,
         reader_query_tile=None, checkpoint_tiles=False):
    B,L,_ = x.shape; a = attention
    q,k,v = a.qkv(x).view(B,L,3,a.h,a.dh).permute(2,0,3,1,4)
    k,v = a.storage(k,v)
    seg = None if segment_bias is None else segment_bias.view(-1,a.h,a.dh)
    if logw is None:
        out = fixed_membership_attention(q,k,v,residents,chunk_size=cfg.chunk_size,
            window_chunks=cfg.window_chunks,rope_theta=a.theta,segment_bias=seg,
            read_weights=weights,ste_centered=centered,dropout_p=dropout,
            query_tile_size=reader_query_tile,checkpoint_tiles=checkpoint_tiles)
    else:
        out = soft_group_attention(q,k,v,residents,logw,chunk_size=cfg.chunk_size,
            rope_theta=a.theta,segment_bias=seg,dropout_p=dropout,
            query_tile_size=reader_query_tile,checkpoint_tiles=checkpoint_tiles)
    return a.out(out.transpose(1,2).reshape(B,L,-1))


class GroupedNativeSSAMixer(NativeSSAMixer):
    """Installer-compatible native mixer with explicit group-wise soft survival."""
    def forward(self, hidden_states, attention_mask=None, past_key_values=None,
                use_cache=False, output_attentions=False, *, ssa_state, ssa_ste_centered,
                ssa_logw=None, ssa_preserve_soft_bias=None, ssa_reader_query_tile=None,
                ssa_checkpoint_tiles=False, **kwargs):
        if ssa_logw is None:
            return super().forward(hidden_states,attention_mask,past_key_values,use_cache,
                output_attentions,ssa_state=ssa_state,ssa_ste_centered=ssa_ste_centered,
                ssa_reader_query_tile=ssa_reader_query_tile,ssa_checkpoint_tiles=ssa_checkpoint_tiles,**kwargs)
        if (use_cache or past_key_values is not None or output_attentions or
                attention_mask is not None or type(ssa_preserve_soft_bias) is not bool):
            raise ValueError('Soft native read requires uncached unpadded inputs and explicit slot-bias policy')
        if self.layer_idx not in ssa_state or self.layer_idx not in ssa_logw:
            raise ValueError('Missing native layer membership or survival mask')
        residents,weights = ssa_state[self.layer_idx]
        if weights is not None:
            raise ValueError('Soft survival replaces hard read-STE weights')
        seg = self.segment_bias if ssa_preserve_soft_bias else None
        out = _mix(self.attention,hidden_states,residents,None,ssa_logw[self.layer_idx],self,seg,
                   ssa_ste_centered,self.attention.p if self.training else 0.,
                   reader_query_tile=ssa_reader_query_tile,checkpoint_tiles=ssa_checkpoint_tiles)
        return out,None,None


class GroupedSSALM(nn.Module):
    """Train pure SSA or a supplied native GDN+SSA reader with explicit groups.

    layer_groups lists one group index per attention head, or None for GDN layers.
    Every group uses cfg's M/W/C geometry. A supplied memberships tuple bypasses
    the sweep for counterfactual reads: edit one group and keep all others fixed.
    compute_scores=False additionally skips scorer replay for hard, no-STE,
    no-grad reads with supplied validated memberships; score outputs are None.
    Reconstruction: rebuild the same explicit reader/scorer, construct this owner,
    then load state_dict. Checkpoints reject a different group mapping/configuration.
    """
    def __init__(self, reader, scorer, *, cfg, group_ids, layer_groups):
        super().__init__()
        if not isinstance(cfg,SSAConfig) or not isinstance(scorer,ConditionedTokenScorer):
            raise TypeError('Provide explicit SSAConfig and shared ConditionedTokenScorer')
        if (cfg.position_mode != 'original' or cfg.evict_mode != 'learned' or
                cfg.chunk_size < 1 or cfg.mem_chunks < 1 or cfg.window_chunks < 0 or
                not 0 <= cfg.evict_delay < cfg.mem_chunks or cfg.ste_temp <= 0):
            raise ValueError('Requires valid learned-SSA geometry and original positions')
        if (type(group_ids) is not tuple or not group_ids or len(set(group_ids)) != len(group_ids) or
                type(layer_groups) is not tuple):
            raise ValueError('Group identifiers and layer/head mapping must be explicit tuples')
        scorer._indices(group_ids,scorer.base.cls.device)
        if scorer.base.M != cfg.mem_chunks or scorer.base.inp.in_features != cfg.d_model:
            raise ValueError('Scorer capacity/width differs from reader geometry')
        if isinstance(reader,SSABackbone):
            if reader.cfg != cfg:
                raise ValueError('Pure reader configuration differs')
            required = set(range(cfg.n_layers)); count = cfg.n_layers
        elif isinstance(reader,NativeSSAHybrid):
            required = set(reader.ssa_layers); count = len(reader.layer_types)
            native = reader.backbone.reader
            if native.config.hidden_size != cfg.d_model:
                raise ValueError('Native hidden width differs from scorer inputs')
            for i in required:
                m = native.model.layers[i].attn
                if (m.attention.h != cfg.n_heads or m.chunk_size != cfg.chunk_size or
                        m.window_chunks != cfg.window_chunks or
                        m.attention.theta != cfg.rope_theta or m.attention.p != cfg.dropout or
                        (m.segment_bias is not None) != cfg.seg_bias or
                        (m.segment_bias is not None and m.segment_bias.shape[0] != cfg.mem_chunks)):
                    raise ValueError('Native SSA layer geometry/semantics differs')
        else:
            raise TypeError('Reader must be SSABackbone or installed NativeSSAHybrid')
        if len(layer_groups) != count:
            raise ValueError('Layer/head mapping length differs from reader')
        used = set()
        for i,groups in enumerate(layer_groups):
            if i not in required:
                if groups is not None:
                    raise ValueError('GDN layers must not have SSA membership groups')
            elif (type(groups) is not tuple or len(groups) != cfg.n_heads or
                  any(type(g) is not int or not 0 <= g < len(group_ids) for g in groups)):
                raise ValueError('Every SSA head must identify an existing group')
            else:
                used.update(groups)
        if used != set(range(len(group_ids))):
            raise ValueError('Every declared group must be read by at least one head')
        self.reader,self.scorer,self.cfg = reader,scorer,cfg
        self.group_ids,self.layer_groups = group_ids,layer_groups

    def get_extra_state(self):
        native,mixers = None,None
        if isinstance(self.reader,NativeSSAHybrid):
            reader = self.reader.backbone.reader
            native = reader.config.to_dict()
            mixers = []
            for i in self.reader.ssa_layers:
                m = reader.model.layers[i].attn
                mixers.append(dict(kind=type(m).__name__,layer=m.layer_idx,chunk_size=m.chunk_size,
                    window_chunks=m.window_chunks,heads=m.attention.h,head_dim=m.attention.dh,
                    rope_theta=m.attention.theta,dropout=m.attention.p,
                    segment_shape=None if m.segment_bias is None else tuple(m.segment_bias.shape)))
        return dict(cfg=asdict(self.cfg),group_ids=self.group_ids,layer_groups=self.layer_groups,
                    native_config=native,native_mixers=mixers)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise RuntimeError('Grouped SSA checkpoint configuration differs')

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids, *, sample_temp, detach_inputs, read_ste, ste_centered,
                grad_checkpoint, anneal, preserve_soft_bias, memberships=None,
                replay_tile_rows=None, reader_query_tile=None, checkpoint_tiles=False, compute_scores=True):
        if input_ids.ndim != 2 or input_ids.dtype != torch.long or not input_ids.numel():
            raise ValueError('Input IDs must be a nonempty int64 [batch,tokens] tensor')
        if any(type(v) is not bool for v in (detach_inputs,read_ste,ste_centered,grad_checkpoint,preserve_soft_bias,compute_scores)):
            raise ValueError('Gradient/checkpoint/slot-bias policies must be explicit booleans')
        if not compute_scores and (memberships is None or anneal is not None or read_ste or torch.is_grad_enabled()):
            raise ValueError('Reader-only execution requires supplied memberships, hard no-STE reads and no_grad')
        if not isinstance(sample_temp,(int,float)) or not math.isfinite(sample_temp) or sample_temp < 0:
            raise ValueError('Sampling temperature must be finite and nonnegative')
        validate_attention_tiling(reader_query_tile,checkpoint_tiles)
        if checkpoint_tiles and replay_tile_rows is None:
            raise ValueError('Tile checkpointing requires an explicit replay tile row limit')
        if replay_tile_rows is not None and (type(replay_tile_rows) is not int or replay_tile_rows < 1):
            raise ValueError('Replay tile rows must be a positive integer or None')
        cfg = self.cfg; C = cfg.chunk_size
        if anneal is not None:
            if cfg.evict_delay:
                raise ValueError('Existing soft-survival semantics do not support delayed eviction')
            if sample_temp:
                raise ValueError('Current soft phase requires greedy membership')
            if type(anneal) is not tuple or len(anneal) != 6:
                raise ValueError('Provide all six existing anneal_logw settings explicitly')
            lam,tau,decay,gain,support,step = anneal
            if (any(type(v) not in (int,float) or not math.isfinite(v) for v in anneal[:4]) or
                    not 0 <= lam <= 1 or tau <= 0 or not 0 <= decay < 1 or gain <= 0 or
                    type(step) is not bool or (support is not None and
                    (type(support) not in (int,float) or not math.isfinite(support) or support >= 0))):
                raise ValueError('Invalid explicit anneal survival settings')
        padded = F.pad(input_ids,(0,(-input_ids.size(1))%C),value=cfg.pad_id)
        native = isinstance(self.reader,NativeSSAHybrid)
        embedding = self.reader.backbone.reader.get_input_embeddings() if native else self.reader.tok
        feats = embedding(padded).view(input_ids.size(0),-1,C,cfg.d_model)
        T = feats.size(1); G = len(self.group_ids)
        if memberships is None:
            grouped = feats[None].expand(G,-1,-1,-1,-1)
            memberships = sweep_group_batch(self.scorer,grouped,cfg,group_ids=self.group_ids,sample_temp=sample_temp)
        scores = probabilities = None
        if compute_scores:
            scores = replay_group_batch(self.scorer,feats,memberships,cfg,
                group_ids=self.group_ids,detach_inputs=detach_inputs,
                tile_rows=replay_tile_rows,checkpoint_tiles=checkpoint_tiles)
            scores = standardize_scores(scores) if cfg.score_norm and scores.numel() else scores
            probabilities = torch.softmax(-scores/cfg.ste_temp,-1)
        else:
            validate_group_memberships(memberships,cfg,groups=G,batch=len(input_ids),chunks=T,device=feats.device)
        weights = None
        if anneal is None and read_ste:
            weights = tuple(ste_weights(p,m,cfg,T) for p,m in zip(probabilities,memberships))
        logw = None
        if anneal is not None:
            from experiments.token_train import anneal_logw
            logw = torch.stack([anneal_logw(s,m,cfg,T,*anneal) for s,m in zip(scores,memberships)])
        state,layer_logw = {},{}
        for i,groups in enumerate(self.layer_groups):
            if groups is not None:
                residents = head_memberships(memberships,head_to_group=groups)
                state[i] = residents,None if weights is None else torch.stack([weights[g] for g in groups],1)
                if logw is not None:
                    layer_logw[i] = torch.stack([logw[g] for g in groups],1)
        if native:
            reader = self.reader.backbone.reader
            if anneal is not None and any(not isinstance(reader.model.layers[i].attn,GroupedNativeSSAMixer) for i in state):
                raise ValueError('Native soft read requires installed GroupedNativeSSAMixer instances')
            if grad_checkpoint != reader.is_gradient_checkpointing:
                if grad_checkpoint:
                    reader.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
                else:
                    reader.gradient_checkpointing_disable()
            logits = reader(inputs_embeds=feats.flatten(1,2),use_cache=False,return_dict=True,
                ssa_state=state,ssa_ste_centered=ste_centered,ssa_logw=layer_logw if logw is not None else None,
                ssa_preserve_soft_bias=preserve_soft_bias,ssa_reader_query_tile=reader_query_tile,
                ssa_checkpoint_tiles=checkpoint_tiles).logits
        else:
            x = self.reader.drop(feats.flatten(1,2))
            for i,block in enumerate(self.reader.blocks):
                def layer(x, block=block, i=i):
                    seg = self.reader.seg if cfg.seg_bias and (logw is None or preserve_soft_bias) else None
                    x = x+_mix(block.attn,block.n1(x),*state[i],layer_logw.get(i),cfg,seg,
                               ste_centered,block.attn.p if self.training else 0.,
                               reader_query_tile=reader_query_tile,checkpoint_tiles=checkpoint_tiles)
                    return x+block.ffn(block.n2(x))
                x = checkpoint(layer,x,use_reentrant=False) if grad_checkpoint and torch.is_grad_enabled() else layer(x)
            logits = F.linear(self.reader.norm(x),self.reader.tok.weight)
        return GroupedOutput(logits[:,:input_ids.size(1)],tuple(memberships),scores,probabilities,logw,
                             reader_query_tile,checkpoint_tiles)
