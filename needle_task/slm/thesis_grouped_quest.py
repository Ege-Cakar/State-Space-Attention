"""Grouped SSA Quest training proposer/shadow, reusing the original equations.

Legacy query coordinates are explicit: gold-answer-row queries are supervised
training diagnostics, not a causal deployment-recovery implementation.
"""
from argparse import Namespace
from types import SimpleNamespace

import torch

from experiments.quest_shadow import epoch_metrics, join_outcomes
from ..ssa import SSABackbone
from ..ssa_parallel import Membership
from .config import HOLA_COMMIT
from .thesis_grouped_ssa import GroupedSSALM
from .thesis_ssa import NativeSSAHybrid, NativeSSAMixer


def _projections(model):
    if not isinstance(model, GroupedSSALM):
        raise TypeError('Require GroupedSSALM')
    if model.cfg.position_mode != 'original':
        raise ValueError('Quest requires original chronological positions')
    reader = model.reader
    if type(reader) is SSABackbone:
        return {i:block.attn.qkv for i,block in enumerate(reader.blocks)}
    if not isinstance(reader,NativeSSAHybrid):
        raise NotImplementedError('Quest requires pure SSA or an installed native SSA hybrid')
    if reader.architecture_manifest.get('source_commit') != HOLA_COMMIT:
        raise ValueError('Native Quest requires the pinned installed source')
    if {i for i,g in enumerate(model.layer_groups) if g is not None} != set(reader.ssa_layers):
        raise ValueError('Native Quest ownership must match installed SSA layers')
    projections = {}
    for i in reader.ssa_layers:
        mixer = reader.backbone.reader.model.layers[i].attn
        if not isinstance(mixer,NativeSSAMixer) or mixer.layer_idx != i:
            raise ValueError('Native Quest requires an installed SSA mixer at each SSA layer')
        a,cfg = mixer.attention,model.cfg
        if (a.h != cfg.n_heads or a.h*a.dh != cfg.d_model or a.theta != cfg.rope_theta or
                mixer.chunk_size != cfg.chunk_size or mixer.window_chunks != cfg.window_chunks):
            raise ValueError('Native Quest mixer geometry differs from configuration')
        projections[i] = a.qkv
    return projections


def install_group_qkv_hooks(model):
    """Capture the actual grouped reader forward; always remove returned hooks in finally."""
    projections = _projections(model)
    grabs = {}
    hooks = [qkv.register_forward_hook(
        (lambda i: lambda m,a,out: grabs.__setitem__(i,out.detach()))(i))
        for i,qkv in projections.items()]
    return grabs,hooks


@torch.no_grad()
def group_flush_scores(model, ids, amask, memberships, grabs, *, selected_group, query_coordinates):
    """Original Quest maxima restricted to reads owned by one explicit group.

    Supply QKV captured from the hard grouped evaluation forward that produced
    memberships, and the already anchored answer mask from source flush_recovery.
    Query-coordinate selection changes no candidate plan or membership trajectory.
    """
    from experiments.quest_shadow import _chunk_mask, flush_scores
    _projections(model)
    if (type(selected_group) is not int or not 0 <= selected_group < len(model.group_ids)
            or len(memberships) != len(model.group_ids)):
        raise ValueError('Select one existing membership group')
    if query_coordinates not in ('legacy_answer_positions', 'causal_prediction_rows'):
        raise ValueError('Choose query coordinates explicitly')
    if (ids.ndim != 2 or ids.dtype != torch.long or amask.shape != ids.shape
            or amask.dtype != torch.bool or amask.device != ids.device):
        raise ValueError('Require int64 token IDs and matching boolean answer mask')
    cfg = model.cfg; B, length = ids.shape; C, H = cfg.chunk_size, cfg.n_heads
    D = cfg.d_model//H; T = (length+C-1)//C
    mem = memberships[selected_group]
    if (not isinstance(mem, Membership) or mem.residents.shape != (B,T,cfg.mem_chunks)
            or mem.valid.shape != (T,cfg.mem_chunks)):
        raise ValueError('Membership does not match the captured batch/sequence geometry')
    query_mask = amask
    if query_coordinates == 'causal_prediction_rows':
        query_mask = torch.zeros_like(amask)
        query_mask[:, :-1] = amask[:, 1:]
    if not B or not length or not query_mask.any(1).all():
        raise ValueError('Every row requires at least one valid query position')
    owners = tuple((i,h) for i, groups in enumerate(model.layer_groups)
                   if groups is not None for h,g in enumerate(groups) if g == selected_group)
    tables = []
    for i in sorted({i for i,h in owners}):
        heads = [h for layer,h in owners if layer == i]
        qkv = grabs.get(i)
        if (not isinstance(qkv,torch.Tensor) or qkv.shape != (B,T*C,3*cfg.d_model)
                or qkv.device != ids.device):
            raise ValueError('Captured QKV does not match the actual grouped forward geometry')
        selected = qkv.view(B,T*C,3,H,D)[:,:,:,heads,:].reshape(B,T*C,3*len(heads)*D)
        # The proxy supplies dimensions only; source equations consume the actual captured QKV.
        proxy = SimpleNamespace(cfg=SimpleNamespace(chunk_size=C,n_heads=len(heads),
                                d_model=len(heads)*D,rope_theta=cfg.rope_theta),blocks=(None,))
        tables.append(flush_scores(proxy,ids,query_mask,mem,{0:selected}))
    bound = torch.stack([table['bound'] for table in tables]).amax(0)
    exact = torch.stack([table['exact'] for table in tables]).amax(0)
    decisions, residents, valid = mem.decisions.cpu(), mem.residents[:,-1].cpu(), mem.valid[-1].cpu()
    evicted = _chunk_mask(decisions,decisions >= 0,B,T,'cpu')
    resident = _chunk_mask(residents,valid[None] & (residents >= 0),B,T,'cpu')
    trig = bound.masked_fill(~evicted,float('-inf')).amax(1)-exact.masked_fill(~resident,float('-inf')).amax(1)
    return dict(bound=bound,exact=exact,trig=trig,C=C,owners=owners,
                selected_group=selected_group,query_coordinates=query_coordinates)


def quest_search(scores, args, *, topk):
    """Return copied source search args/proposer; source builds exclusions and fallback.

    Pass both returned objects into existing recovery_credit/recover_group. The
    source chronological token-start plan already excludes residents/window at
    the chosen anchor. Never substitute a plan built from these score tables.
    """
    if type(topk) is not int or topk < 0:
        raise ValueError('Quest topk must be a nonnegative integer')
    copied = Namespace(**vars(args))
    if not topk:
        return copied,None
    bound, C = scores['bound'],scores['C']
    if not isinstance(bound,torch.Tensor) or bound.ndim != 2 or type(C) is not int or C < 1:
        raise ValueError('Quest scores require a per-row chunk table and chunk size')
    if getattr(args,'head_decide',False) or getattr(args,'retrieve',False):
        raise ValueError('Historical Quest proposer requires headless recovery with fallback')
    copied.search_fallback = 1

    def propose(full_plan):
        result = []
        for b, starts in full_plan:
            if (type(b) is not int or not 0 <= b < bound.size(0) or starts.ndim != 1
                    or starts.dtype != torch.long or ((starts < 0) | (starts % C != 0)
                    | (starts >= C*bound.size(1))).any()):
                raise ValueError('Candidates must be original chronological chunk token-starts')
            order = bound[b,(starts//C).long().to(bound.device)].argsort(descending=True)[:topk]
            result.append((b,starts[order.to(starts.device)]))
        return result
    return copied,propose
