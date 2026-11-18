"""SSA membership plumbing and dense hard-reader reference, without a new scorer policy.

Caller-provided groups can share or own scorer parameters and can map independently
to layers/heads. No sharing, conditioning, budget, soft-phase or recovery choice is
inferred. NativeSSAMixer fits the pinned FLA token-mixer interface.
"""
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..ssa import ScorerMHA, SSAAttention, apply_rope, rope_tables
from ..ssa_parallel import Membership, sweep_decisions


def sweep_groups(scorers, features, configs, *, sample_temp):
    """Reuse the current hard sweep for each explicit scorer/features/config group.

    Features are supplied, not derived: raw-token versus hidden conditioning and
    parameter sharing are the caller's visible choices. M is capacity per group.
    This is decision-only; online scorer replay/STE/soft/recovery remain separate.
    """
    if not scorers or not len(scorers) == len(features) == len(configs):
        raise ValueError('Each group requires a scorer, feature tensor and configuration')
    if not isinstance(sample_temp, (int, float)) or not 0 <= sample_temp < float('inf'):
        raise ValueError('sample_temp must be finite and nonnegative')
    for scorer, feats, cfg in zip(scorers, features, configs):
        if not isinstance(scorer, nn.Module) or feats.ndim != 4 or feats.shape[2:] != (cfg.chunk_size,cfg.d_model):
            raise ValueError('Group features must be [batch,chunks,chunk_size,d_model]')
        if any(isinstance(m, (nn.Dropout,ScorerMHA)) and m.p for m in scorer.modules()):
            raise ValueError('Decision scorers must be dropout-free, as in current token SSA')
    with torch.no_grad():
        return tuple(sweep_decisions(s, f, f.size(1), cfg, sample_temp=sample_temp)
                     for s,f,cfg in zip(scorers,features,configs))


def head_memberships(groups, *, head_to_group):
    """Map explicit Membership objects to resident ids [B,H,T,M], preserving slot order."""
    if not groups or not head_to_group or any(type(g) is not int or not 0 <= g < len(groups) for g in head_to_group):
        raise ValueError('Every head must name an existing membership group')
    selected = [groups[g] for g in head_to_group]
    if any(not isinstance(m, Membership) for m in selected):
        raise ValueError('Groups must contain current SSA Membership objects')
    shape = selected[0].residents.shape
    if any(m.residents.shape != shape or m.valid.shape != shape[1:] for m in selected):
        raise ValueError('Heads in one mixer require matching batch/chunk/capacity dimensions')
    return torch.stack([m.residents.masked_fill(~m.valid[None], -1) for m in selected],1)


def validate_attention_tiling(query_tile_size, checkpoint_tiles):
    if (query_tile_size is not None and (type(query_tile_size) is not int or query_tile_size < 1)
            or type(checkpoint_tiles) is not bool):
        raise ValueError('Query tile must be a positive integer or None; checkpoint policy must be boolean')


def _tiled_hard_read(q, k, v, residents, C, w, theta, seg, weights, centered, tile_size, recompute):
    """Gather only resident/window/current keys; preserve original positions and slot order."""
    B,H,L,D = q.shape; T,M = residents.shape[2:]
    cos,sin = rope_tables(torch.arange(L,device=q.device),D,theta,q.dtype)
    qr,kr = apply_rope(q,cos,sin),apply_rope(k,cos,sin)
    b = torch.arange(B,device=q.device)[:,None,None,None]
    h = torch.arange(H,device=q.device)[None,:,None,None]
    offsets = torch.arange(C,device=q.device)

    def tile(qr, kr, v, seg, weights, start, stop):
        chunks = torch.arange(start,stop,device=q.device); n = stop-start
        r = residents[:,:,start:stop]
        memory = (r[...,None]*C+offsets).flatten(-2)
        local = ((chunks[:,None]-w+torch.arange(w+1,device=q.device))[...,None]*C+offsets).flatten(-2)
        positions = torch.cat((memory,local[None,None].expand(B,H,-1,-1)),-1)
        live = torch.cat(((r >= 0).repeat_interleave(C,-1),
                          ((local >= 0)&(local < L))[None,None].expand(B,H,-1,-1)),-1)
        indices = positions.clamp(0,L-1)
        keys,values = kr[b,h,indices],v[b,h,indices]
        lo,hi = start*C,min(stop*C,L)
        queries = F.pad(qr[:,:,lo:hi],(0,0,0,n*C-(hi-lo))).reshape(B,H,n,C,D)
        logits = (queries @ keys.transpose(-1,-2))/D**.5
        if seg is not None:
            bias = torch.einsum('bhtcd,mhd->bhtcm',queries,seg)/D**.5
            logits[...,:M*C] += bias.repeat_interleave(C,-1)
        query_positions = chunks[:,None]*C+offsets
        valid = live[...,None,:] & (positions[...,None,:] <= query_positions[None,None,:,:,None])
        probs = logits.masked_fill(~valid,torch.finfo(q.dtype).min).softmax(-1)
        if weights is not None:
            memory_weights = weights[:,:,start:stop].repeat_interleave(C,-1)
            probs = probs*torch.cat((memory_weights,torch.ones_like(memory_weights[...,:1]).expand(B,H,n,(w+1)*C)),-1)[...,None,:]
            if centered:
                probs = probs/probs.sum(-1,keepdim=True).clamp_min(torch.finfo(q.dtype).tiny)
        return (probs @ values).reshape(B,H,n*C,D)[:,:,:hi-lo]

    stride = max(1,tile_size//C)
    def run(start):
        inputs = (qr,kr,v,seg,weights,start,min(start+stride,T))
        return checkpoint(tile,*inputs,use_reentrant=False) if recompute and torch.is_grad_enabled() else tile(*inputs)
    return torch.cat([run(start) for start in range(0,T,stride)],2)


def fixed_membership_attention(q, k, v, residents, *, chunk_size, window_chunks,
                               rope_theta, segment_bias, read_weights, ste_centered, dropout_p,
                               query_tile_size=None, checkpoint_tiles=False):
    """Dense current-SSA hard read with original RoPE positions and head-specific residents.

    Q/K/V are unrotated [B,H,L,D]. Residents are [B,H,ceil(L/C),M], -1 empty.
    Segment bias is [M,H,D] or None; STE read weights are [B,H,T,M] or None,
    with forward value exactly one. The output is [B,H,L,D]. Default execution is
    the dense reference; explicit tiles gather only readable keys. Both retain
    the whole prefix Q/K/V for training and are not deployment caches. Nonzero
    dropout uses dense execution to preserve the existing RNG draw layout.
    Hard query tiles align to complete chunks: the effective token cap is
    max(chunk_size, query_tile_size), including when a smaller tile is requested.
    """
    validate_attention_tiling(query_tile_size,checkpoint_tiles)
    if (q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or
            type(chunk_size) is not int or chunk_size < 1 or
            type(window_chunks) is not int or window_chunks < 0):
        raise ValueError('Q/K/V shapes and chunk/window geometry must be explicit and valid')
    B,H,L,D = q.shape; T = (L+chunk_size-1)//chunk_size
    if not L or D % 2 or type(ste_centered) is not bool or not 0 <= dropout_p < 1:
        raise ValueError('Requires nonempty sequence, even head width and valid STE/dropout settings')
    if residents.ndim != 4 or residents.shape[:3] != (B,H,T) or residents.shape[-1] < 1 or residents.dtype != torch.long:
        raise ValueError('Residents must be int64 [batch,heads,chunks,positive_capacity]')
    M = residents.shape[-1]; live = residents >= 0
    limit = torch.arange(T,device=q.device)[None,None,:,None]-window_chunks
    if (residents < -1).any() or ((residents >= limit) & live).any():
        raise ValueError('Memory residents must precede the past-window boundary')
    ordered = residents.sort(-1).values
    if ((ordered[...,1:] == ordered[...,:-1]) & (ordered[...,1:] >= 0)).any():
        raise ValueError('Duplicate resident chunks would duplicate attention mass')
    if segment_bias is not None and segment_bias.shape != (M,H,D):
        raise ValueError('Segment bias must have shape [capacity,heads,head_dim]')
    if read_weights is not None and (read_weights.shape != residents.shape or not bool((read_weights == 1).all())):
        raise ValueError('Hard-reader STE weights must have resident shape and forward value one')
    if query_tile_size is not None and dropout_p == 0:
        return _tiled_hard_read(q,k,v,residents,chunk_size,window_chunks,rope_theta,
            segment_bias,read_weights,ste_centered,query_tile_size,checkpoint_tiles)
    positions = torch.arange(L,device=q.device); chunks = positions//chunk_size
    cos,sin = rope_tables(positions,D,rope_theta,q.dtype)
    qr,kr = apply_rope(q,cos,sin),apply_rope(k,cos,sin)
    slot_of = torch.full((B,H,T,T),-1,dtype=torch.long,device=q.device)
    slots = torch.arange(M,device=q.device).expand_as(residents)
    slot_of.scatter_reduce_(-1,residents.clamp_min(0),slots.masked_fill(~live,-1),reduce='amax')
    slots = slot_of.index_select(2,chunks).index_select(3,chunks)
    memory = slots >= 0
    local = (chunks[None] >= chunks[:,None]-window_chunks) & (positions[None] <= positions[:,None])
    logits = (qr @ kr.transpose(-1,-2))/D**.5
    if segment_bias is not None:
        bias = torch.einsum('bhld,mhd->bhlm',qr,segment_bias)/D**.5
        logits = logits + bias.gather(-1,slots.clamp_min(0)).masked_fill(~memory,0)
    probs = logits.masked_fill(~(memory | local),torch.finfo(logits.dtype).min).softmax(-1)
    if read_weights is not None:
        weights = read_weights.index_select(2,chunks).gather(-1,slots.clamp_min(0))
        probs = probs * torch.where(memory,weights,1)
        if ste_centered:
            probs = probs/probs.sum(-1,keepdim=True).clamp_min(torch.finfo(q.dtype).tiny)
    return F.dropout(probs,dropout_p,training=dropout_p > 0) @ v


class NativeSSAMixer(nn.Module):
    """Explicit supplied SSA projections/bias, callable inside an unchanged FLA block.

    Pass ssa_state={layer_idx: (head_residents, head_read_weights)} at every forward.
    No mutable hidden membership, scorer creation, generation cache or soft-phase
    fallback. Replacing an FLA block's mixer changes its attention but preserves
    the surrounding native normalization/MLP. This is not a legacy checkpoint loader.
    """
    def __init__(self, attention, *, layer_idx, chunk_size, window_chunks, segment_bias):
        super().__init__()
        if not isinstance(attention, SSAAttention):
            raise TypeError('Provide current SSA attention projections explicitly')
        if type(layer_idx) is not int or layer_idx < 0:
            raise ValueError('layer_idx must be a nonnegative integer')
        self.attention = attention
        self.layer_idx, self.chunk_size, self.window_chunks = layer_idx,chunk_size,window_chunks
        self.segment_bias = segment_bias

    def forward(self, hidden_states, attention_mask=None, past_key_values=None,
                use_cache=False, output_attentions=False, *, ssa_state, ssa_ste_centered,
                ssa_reader_query_tile=None, ssa_checkpoint_tiles=False, **kwargs):
        if use_cache or past_key_values is not None or output_attentions:
            raise ValueError('SSA reference mixer supports uncached logits only')
        if kwargs.get('ssa_anneal') is not None:
            raise ValueError('Soft-phase SSA integration requires an explicit separate contract')
        if attention_mask is not None and (attention_mask.shape != hidden_states.shape[:2] or not bool((attention_mask == 1).all())):
            raise ValueError('SSA reference mixer requires unpadded equal-length inputs')
        if not isinstance(ssa_state,Mapping) or self.layer_idx not in ssa_state:
            raise ValueError('Every SSA layer requires explicit current-call membership and read weights')
        residents, weights = ssa_state[self.layer_idx]
        a = self.attention; B,L,_ = hidden_states.shape
        q,k,v = a.qkv(hidden_states).view(B,L,3,a.h,a.dh).permute(2,0,3,1,4)
        k,v = a.storage(k,v)
        seg = None if self.segment_bias is None else self.segment_bias.view(-1,a.h,a.dh)
        out = fixed_membership_attention(q,k,v,residents,chunk_size=self.chunk_size,
            window_chunks=self.window_chunks,rope_theta=a.theta,segment_bias=seg,
            read_weights=weights,ste_centered=ssa_ste_centered,dropout_p=a.p if self.training else 0.,
            query_tile_size=ssa_reader_query_tile,checkpoint_tiles=ssa_checkpoint_tiles)
        return a.out(out.transpose(1,2).reshape(B,L,-1)),None,None


def validate_hybrid_layout(layer_types, mixers, *, hidden_size, placeholder_layers):
    """Validate the explicit replacement plan before mutating any native layer."""
    if (type(layer_types) is not tuple or not {'gdn','ssa'}.issubset(layer_types) or
            any(t not in ('gdn','ssa') for t in layer_types)):
        raise ValueError('Final layout must explicitly contain GDN and SSA layers')
    required = {i for i,t in enumerate(layer_types) if t == 'ssa'}
    if (not isinstance(mixers,Mapping) or any(type(i) is not int for i in mixers) or
            set(mixers) != required or set(placeholder_layers) != required):
        raise ValueError('Supply exactly one mixer for each full-attention placeholder')
    for i,m in mixers.items():
        if not isinstance(m,NativeSSAMixer) or m.layer_idx != i:
            raise ValueError('Mixer layer_idx must match its explicit placement')
        a = m.attention
        if a.qkv.in_features != hidden_size or a.qkv.out_features != 3*hidden_size or a.out.out_features != hidden_size:
            raise ValueError('SSA projections must match native hidden width')
        if m.segment_bias is not None and (m.segment_bias.ndim != 2 or m.segment_bias.shape[1] != hidden_size):
            raise ValueError('SSA slot bias must have shape [capacity,native_hidden_size]')


class NativeSSAHybrid(nn.Module):
    """Installed pinned reader with caller-managed scorers and hard memberships."""
    def __init__(self, backbone, layer_types):
        super().__init__()
        self.backbone = backbone
        self.layer_types = layer_types
        self.ssa_layers = tuple(i for i,t in enumerate(layer_types) if t == 'ssa')
        self.architecture_manifest = dict(layer_types=layer_types,
            reader_parameters=sum(p.numel() for p in self.parameters()),
            scorer_parameters_included=False, streaming_supported=False,
            implementation='Pinned native GDN/MLP plus dense current-SSA hard read')

    def forward(self, input_ids, attention_mask=None, *, ssa_state, ssa_ste_centered, grad_checkpoint=False):
        if not isinstance(ssa_state,Mapping) or set(ssa_state) != set(self.ssa_layers):
            raise ValueError('Provide current membership/read weights for exactly the SSA layers')
        if attention_mask is not None and (attention_mask.shape != input_ids.shape or not bool((attention_mask == 1).all())):
            raise ValueError('Initial hybrid adapter requires unpadded equal-length batches')
        reader = self.backbone.reader
        if grad_checkpoint != reader.is_gradient_checkpointing:
            if grad_checkpoint:
                reader.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            else:
                reader.gradient_checkpointing_disable()
        return reader(input_ids=input_ids,attention_mask=None,use_cache=False,return_dict=True,
                      output_attentions=False,ssa_state=ssa_state,ssa_ste_centered=ssa_ste_centered).logits


def install_native_ssa(backbone, *, layer_types, mixers):
    """Replace exactly the full-attention placeholders of a verified native backbone.

    Validates the entire plan first, then mutates the supplied backbone in place
    and returns its hard-read wrapper. Existing native GDN/MLP weights are retained;
    supplied SSA weights are neither copied from attention nor reinitialized.
    Reconstruct using the same explicit factory before loading its state_dict;
    the upstream HuggingFace config alone cannot reconstruct these custom mixers.
    """
    from .thesis_backbones import ThesisBackboneLM
    if not isinstance(backbone,ThesisBackboneLM):
        raise TypeError('A verified pinned ThesisBackboneLM is required')
    native = backbone.reader; cfg = native.config
    if (cfg.attn is None or cfg.attn['window_size'] is not None or
            cfg.use_gdn_swa or cfg.attnres_block_size is not None):
        raise ValueError('Start from plain GDN with explicit full-attention placeholders')
    if len(native.model.layers) != len(layer_types):
        raise ValueError('Final layout length differs from the native reader')
    validate_hybrid_layout(layer_types,mixers,hidden_size=cfg.hidden_size,
                           placeholder_layers=cfg.attn['layers'])
    from fla.layers.attn import Attention
    from fla.layers.gated_deltanet import GatedDeltaNet
    for i,layer in enumerate(native.model.layers):
        expected = Attention if i in mixers else GatedDeltaNet
        if not isinstance(layer.attn,expected):
            raise ValueError('Native layer type differs from the declared placeholder layout')
        if i in mixers:
            old = layer.attn.q_proj.weight
            if any(p.device != old.device or p.dtype != old.dtype for p in mixers[i].parameters()):
                raise ValueError('Supplied SSA parameters must match native device/dtype explicitly')
    for i,mixer in mixers.items():
        native.model.layers[i].attn = mixer
    wrapper = NativeSSAHybrid(backbone,layer_types)
    from .config import HOLA_COMMIT
    wrapper.architecture_manifest['source_commit'] = HOLA_COMMIT
    return wrapper
