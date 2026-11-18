"""Soft attention teacher split by actual SSA layer/head ownership.

Preserve the source current-mode independent dropout forward and detached mass.
Native hybrids execute their actual reader graph; hooks inspect only SSA reads.
"""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from ..ssa import SSABackbone, apply_rope, rope_tables
from .thesis_grouped_ssa import GroupedSSALM, GroupedNativeSSAMixer, _mix
from .thesis_ssa import NativeSSAHybrid, head_memberships
from .config import HOLA_COMMIT


def native_teacher_mixers(model):
    """Resolve exact installed SSA layers of the verified native hybrid graph."""
    hybrid = model.reader
    if (not isinstance(hybrid,NativeSSAHybrid) or
            hybrid.architecture_manifest.get('source_commit') != HOLA_COMMIT):
        raise ValueError('Native teacher requires the verified pinned SSA installer')
    native = hybrid.backbone.reader
    mixers = {i:native.model.layers[i].attn for i in hybrid.ssa_layers}
    if (set(mixers) != {i for i,g in enumerate(model.layer_groups) if g is not None} or
            any(type(m) is not GroupedNativeSSAMixer or m.layer_idx != i for i,m in mixers.items())):
        raise ValueError('Native soft teacher requires exact installed GroupedNativeSSAMixer layers')
    cfg = model.cfg
    for mixer in mixers.values():
        a = mixer.attention
        if (a.h != cfg.n_heads or a.h*a.dh != cfg.d_model or a.theta != cfg.rope_theta or
                a.p != cfg.dropout or mixer.chunk_size != cfg.chunk_size or
                mixer.window_chunks != cfg.window_chunks or
                (mixer.segment_bias is not None) != cfg.seg_bias or
                (mixer.segment_bias is not None and mixer.segment_bias.shape != (cfg.mem_chunks,cfg.d_model))):
            raise ValueError('Native teacher mixer geometry/semantics differs from configuration')
    return native,mixers


@torch.no_grad()
def group_attention_mass(model, ids, answer_mask, output, *, preserve_soft_bias, query_tile=64):
    """[G,B,T] mass from owning SSA reads; no scorer resweep or mode changes.

    Source coordinates are answer_position-1, original RoPE, and chunks strictly
    before the first prediction chunk. Native QKV hooks see the actual normalized
    input after preceding GDN/MLP computation with fixed supplied states/survival.
    query_tile bounds temporary target-row attention, preserving every selected
    query and its complete key softmax. Only floating-point sum order changes.
    """
    from experiments.parallel_train import answer_prediction_rows
    if not isinstance(model,GroupedSSALM):
        raise TypeError('Require GroupedSSALM')
    if type(query_tile) is not int or query_tile < 1:
        raise ValueError('query_tile must be a positive integer')
    pure = isinstance(model.reader,SSABackbone)
    native,mixers = (None,None) if pure else native_teacher_mixers(model)
    if output.log_survival is None or type(preserve_soft_bias) is not bool:
        raise ValueError('Require soft survival and an explicit teacher slot-bias policy')
    if ids.ndim != 2 or ids.dtype != torch.long or answer_mask.shape != ids.shape or answer_mask.dtype != torch.bool:
        raise ValueError('Require token IDs and boolean answer mask with matching batch/token axes')
    cfg = model.cfg; B,L = ids.shape; C,H = cfg.chunk_size,cfg.n_heads
    T = (L+C-1)//C; G = len(model.group_ids); Dh = cfg.d_model//H
    logw = output.log_survival.detach()
    if logw.shape != (G,B,T,T) or len(output.memberships) != G:
        raise ValueError('Teacher group/batch/chunk geometry differs from the supplied forward')
    rows,valid = answer_prediction_rows(answer_mask)
    mass = logw.new_zeros(G,B,T)
    if not bool((rows[:,0]//C).any()):
        return mass
    padded = F.pad(ids,(0,(-L)%C),value=cfg.pad_id)
    positions = torch.arange(T*C,device=ids.device); A = rows.size(1)

    def accumulate(qkv, residents, bias, seg, groups, attention):
        if qkv.shape != (B,T*C,3*cfg.d_model):
            raise ValueError('Actual SSA QKV shape differs from teacher geometry')
        q,k,_ = qkv.view(B,T*C,3,H,Dh).permute(2,0,3,1,4)
        k, = attention.storage(k)  # The teacher reads the same stored-precision keys as the student.
        cos,sin = rope_tables(positions,Dh,attention.theta,q.dtype)
        k = apply_rope(k,cos,sin)
        owners = {g:[h for h,owner in enumerate(groups) if owner == g] for g in sorted(set(groups))}
        for start in range(0,A,query_tile):
            selected = rows[:,start:start+query_tile]; a = selected.size(1)
            qa = q.gather(2,selected[:,None,:,None].expand(B,H,a,Dh))
            qa = apply_rope(qa,cos[selected][:,None],sin[selected][:,None])
            chunks = (selected//C)[:,None,:,None]
            read_bias = bias.gather(2,chunks.expand(B,H,a,T))
            if seg is not None:
                slots = residents.gather(2,chunks.expand(B,H,a,cfg.mem_chunks))
                slot_bias = torch.einsum('bhad,mhd->bham',qa,seg.view(-1,H,Dh))/Dh**.5
                slot_bias = slot_bias.masked_fill(slots < 0,0)
                read_bias.scatter_add_(-1,slots.clamp_min(0),slot_bias)
            logits = (qa@k.transpose(-1,-2))/Dh**.5
            logits.add_(read_bias.repeat_interleave(C,-1))
            logits.masked_fill_(positions[None,None,None] > selected[:,None,:,None],-torch.inf)
            probabilities = logits.softmax(-1)
            probabilities.mul_(valid[:,None,start:start+a,None])
            for g,heads in owners.items():
                mass[g] += probabilities[:,heads].sum((1,2)).view(B,T,C).sum(-1)
            del qa,read_bias,logits,probabilities

    if pure:
        reader = model.reader; x = reader.drop(reader.tok(padded))
        seg = reader.seg if cfg.seg_bias and preserve_soft_bias else None
        for block,groups in zip(reader.blocks,model.layer_groups):
            residents = head_memberships(output.memberships,head_to_group=groups)
            bias = torch.stack([logw[g] for g in groups],1); normed = block.n1(x)
            accumulate(block.attn.qkv(normed),residents,bias,seg,groups,block.attn)
            x = x+_mix(block.attn,normed,residents,None,bias,cfg,seg,False,
                       block.attn.p if model.training else 0.,
                       reader_query_tile=output.reader_query_tile,checkpoint_tiles=False)
            x = x+block.ffn(block.n2(x))
    else:
        states,biases,hooks,seen = {},{},[],set()
        try:
            for i,mixer in mixers.items():
                groups = model.layer_groups[i]
                def prepare(module, inputs, i=i, groups=groups):
                    states[i] = head_memberships(output.memberships,head_to_group=groups),None
                    biases[i] = torch.stack([logw[g] for g in groups],1)
                def release(module, inputs, result, i=i):
                    states.pop(i); biases.pop(i)
                def collect(module, inputs, qkv, i=i, mixer=mixer, groups=groups):
                    if i in seen:
                        raise ValueError('Native teacher executed an SSA projection more than once')
                    if i not in states:
                        raise ValueError('Native teacher QKV must execute inside its owning SSA mixer')
                    seen.add(i)
                    seg = mixer.segment_bias if preserve_soft_bias else None
                    accumulate(qkv,states[i][0],biases[i],seg,groups,mixer.attention)
                hooks.append(mixer.register_forward_pre_hook(prepare))
                hooks.append(mixer.attention.qkv.register_forward_hook(collect))
                hooks.append(mixer.register_forward_hook(release))
            # Teacher consumes QKV only; avoid allocating full-vocabulary prefix logits.
            native(inputs_embeds=native.get_input_embeddings()(padded),use_cache=False,return_dict=True,
                logits_to_keep=1,output_attentions=False,output_hidden_states=False,
                ssa_state=states,ssa_ste_centered=False,ssa_logw=biases,
                ssa_preserve_soft_bias=preserve_soft_bias,
                ssa_reader_query_tile=output.reader_query_tile,ssa_checkpoint_tiles=False)
            if seen != set(mixers):
                raise ValueError('Native teacher did not execute every declared SSA layer')
        finally:
            for hook in hooks:
                hook.remove()
    return mass.masked_fill(torch.arange(T,device=ids.device)[None,None] >= (rows[:,:1]//C)[None],0.)


@dataclass
class GroupDistillation:
    loss: torch.Tensor
    per_group: torch.Tensor
    active: torch.Tensor


def group_distillation(scores, memberships, mass, *, temperature, group_weights):
    """Existing slate KL per group, then caller-weighted sum (no implicit mean).

    Explicit weights of one sum groups; 1/G averages all groups. The caller must
    choose, including how inactive groups affect normalization. Empty decisions
    or zero teacher mass skip that group's auxiliary teacher, as in token_train.
    """
    from experiments.token_train import anneal_distill_loss
    if type(temperature) not in (int,float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Distillation temperature must be finite and positive')
    if (scores.ndim != 4 or mass.ndim != 3 or mass.shape[:2] != scores.shape[:2] or
            len(memberships) != scores.shape[0] or mass.requires_grad or
            mass.device != scores.device or not torch.isfinite(mass).all() or (mass < 0).any()):
        raise ValueError('Require aligned student scores and detached nonnegative finite group mass')
    if (not isinstance(group_weights,torch.Tensor) or group_weights.shape != (scores.shape[0],) or
            group_weights.requires_grad or not torch.isfinite(group_weights).all() or (group_weights < 0).any()):
        raise ValueError('Provide explicit finite nonnegative detached group weights')
    if any(m.cands.shape != scores[g].shape for g,m in enumerate(memberships)):
        raise ValueError('Membership slates must match each group score tensor')
    active = (mass.sum((1,2)) > 0) & (scores.shape[2] > 0)
    losses = torch.stack([anneal_distill_loss(scores[g],m,mass[g],temperature)
                          if bool(active[g]) else scores[g].sum()*0 for g,m in enumerate(memberships)])
    return GroupDistillation((losses*group_weights.to(losses)).sum(),losses,active)
