"""One full-width token scorer, conditioned only through learned layer/head CLS offsets.

No recurrent state enters this module. Identifiers, table parameterization and
initialization are required configuration, separate from experiment/run defaults.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from ..ssa import ScorerMHA
from ..ssa_parallel import TokenScorer


@dataclass(frozen=True)
class ConditioningConfig:
    layer_ids: tuple[int, ...]
    head_ids: tuple[int, ...]  # Empty is valid for layer-only membership.
    injection: str             # Contract: 'cls' only.
    table_mode: str            # Required: 'additive' or 'joint'.
    init_std: float

    def __post_init__(self):
        for name in ('layer_ids','head_ids'):
            ids = getattr(self,name)
            if type(ids) is not tuple or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
                raise ValueError(f'{name} must explicitly list unique nonnegative identifiers')
        if not self.layer_ids or self.injection != 'cls' or self.table_mode not in ('additive','joint'):
            raise ValueError('Requires layer identifiers, CLS-only injection and explicit table mode')
        if type(self.init_std) not in (int,float) or not math.isfinite(self.init_std) or self.init_std < 0:
            raise ValueError('Condition initialization std must be finite and nonnegative')


class ConditionedTokenScorer(nn.Module):
    """Wrap the existing TokenScorer without copying or shrinking its trunk.

    Additive tables use layer + optional head offsets; joint tables allocate one
    row per declared layer × (None plus declared heads). None means layer-shared
    membership. A group offset is added to every resident/candidate CLS only.
    """
    def __init__(self, base, config):
        super().__init__()
        if not isinstance(base,TokenScorer) or not isinstance(config,ConditioningConfig):
            raise TypeError('Provide an existing TokenScorer and explicit ConditioningConfig')
        if any(isinstance(m,(ScorerMHA,nn.Dropout)) and m.p for m in base.modules()):
            raise ValueError('Shared conditioned scorer must be dropout-free')
        if not base.blocks:
            raise ValueError('Conditioned scoring requires at least one transformer block')
        self.base, self.config = base,config
        d = base.inp.out_features
        shapes = ((len(config.layer_ids),d),(len(config.head_ids),d)) if config.table_mode == 'additive' else ()
        self.register_parameter('layer_conditions',nn.Parameter(base.cls.new_empty(shapes[0])) if shapes else None)
        self.register_parameter('head_conditions',nn.Parameter(base.cls.new_empty(shapes[1])) if shapes else None)
        self.register_parameter('group_conditions',None if shapes else
                                nn.Parameter(base.cls.new_empty(len(config.layer_ids)*(len(config.head_ids)+1),d)))
        for p in (self.layer_conditions,self.head_conditions,self.group_conditions):
            if p is not None:
                nn.init.normal_(p,0,config.init_std)

    def get_extra_state(self):
        return asdict(self.config)

    def set_extra_state(self, state):
        if state != asdict(self.config):
            raise RuntimeError('Checkpoint conditioning configuration/identifier order differs')

    def _indices(self, group_ids, device):
        layers,heads = self.config.layer_ids,(None,)+self.config.head_ids
        if not group_ids or any(type(g) is not tuple or len(g) != 2 or
                                type(g[0]) is not int or (g[1] is not None and type(g[1]) is not int) or
                                g[0] not in layers or g[1] not in heads for g in group_ids):
            raise ValueError('Each group must identify a declared layer and head (or None)')
        return (torch.tensor([layers.index(g[0]) for g in group_ids],device=device),
                torch.tensor([heads.index(g[1]) for g in group_ids],device=device))

    def _condition(self, group_ids, device):
        layer,head = self._indices(group_ids,device)
        if self.group_conditions is not None:
            return self.group_conditions[layer*(len(self.config.head_ids)+1)+head]
        result = self.layer_conditions[layer]
        if self.config.head_ids:
            result = result + self.head_conditions[(head-1).clamp_min(0)]*(head > 0)[:,None]
        return result

    def forward(self, res, cand, win, slate_pos=None, *, group_ids):
        """One condition identifier per batch row; token input contract matches TokenScorer."""
        b = self.base
        if (res.ndim != 4 or cand.shape != (res.shape[0],1,*res.shape[2:]) or
                win.ndim != 4 or win.shape[0] != res.shape[0] or win.shape[2:] != res.shape[2:] or
                res.shape[1] > b.M or res.shape[2:] != (b.pos.num_embeddings,b.inp.in_features) or
                len(group_ids) != res.shape[0]):
            raise ValueError('Explicit condition IDs and raw-token slate shapes must match the shared scorer')
        B,_,C,_ = res.shape
        x = b.inp(torch.cat([res,cand],dim=1)) + b.pos.weight[None,None]
        ns = x.size(1); ids = torch.arange(ns,device=x.device)
        x = x+b.seg(ids)[None,:,None,:]
        toks = [x.reshape(B,ns*C,-1)]
        if win.size(1):
            wn = win.size(1)
            wseg = b.seg(torch.full((wn,),b.M+1,device=x.device))
            toks.append((b.inp(win)+b.pos.weight[None,None]+wseg[None,:,None,:]).reshape(B,wn*C,-1))
        cls = (b.cls+b.seg(ids))[None].expand(B,ns,-1)
        if b.posf is not None and slate_pos is not None:
            cls = cls+b.posf(slate_pos[...,None].to(cls.dtype))
        cls = cls+self._condition(group_ids,cls.device)[:,None]
        y = torch.cat([cls]+toks,dim=1)
        for block in b.blocks[:-1]:
            y = y+block['attn'](block['n1'](y))
            y = y+block['ffn'](block['n2'](y))
        block = b.blocks[-1]; cls = y[:,:ns]
        cls = cls+block['attn'].forward_queries(block['n1'](cls),block['n1'](y))
        y = cls+block['ffn'](block['n2'](cls))
        scores = b.head(y[:,:ns]).squeeze(-1)
        if b.age_gain is not None:
            scores = scores+b.age_gain*(torch.arange(ns,device=scores.device,dtype=scores.dtype)/max(ns-1,1))
        return scores

    def forward_groups(self, res, cand, win, slate_pos=None, *, group_ids):
        """Score [group,batch,...] slates in one shared-trunk call, preserving gradients."""
        if res.ndim != 5 or len(group_ids) != res.shape[0] or cand.shape[:2] != res.shape[:2] or win.shape[:2] != res.shape[:2]:
            raise ValueError('Grouped slates require matching group/batch axes and explicit IDs')
        G,B = res.shape[:2]
        positions = None if slate_pos is None else slate_pos.flatten(0,1)
        scores = self(res.flatten(0,1),cand.flatten(0,1),win.flatten(0,1),slate_pos=positions,
                      group_ids=tuple(g for g in group_ids for _ in range(B)))
        return scores.view(G,B,-1)

    def for_group(self, layer_id, head_id):
        """Non-owning callable view for existing sweep_decisions/batched_scorer.

        Register, optimize and save THIS shared module once; views own no parameters
        and must not be used as standalone checkpoint/optimizer modules.
        """
        self._indices(((layer_id,head_id),),self.base.cls.device)
        return _GroupView(self,(layer_id,head_id))

    def parameter_count(self):
        trunk = sum(p.numel() for p in self.base.parameters())
        total = sum(p.numel() for p in self.parameters())
        return dict(shared_trunk=trunk,conditioning=total-trunk,total=total)


class _GroupView(nn.Module):
    def __init__(self, shared, group_id):
        super().__init__()
        # Keep a strong reference without registering a second copy in state_dict.
        self.__dict__['_shared'] = shared
        self.group_id = group_id

    @property
    def posf(self):
        return self._shared.base.posf

    def forward(self, res, cand, win, slate_pos=None):
        return self._shared(res,cand,win,slate_pos=slate_pos,group_ids=(self.group_id,)*res.shape[0])


class _GroupBatchView(_GroupView):
    def forward(self, res, cand, win, slate_pos=None):
        # batched_scorer flattens [combined_batch,decision] in row-major order.
        if res.shape[0] % len(self.group_id):
            raise ValueError('Scorer replay rows must align with the explicit grouped batch')
        repeat = res.shape[0]//len(self.group_id)
        return self._shared(res,cand,win,slate_pos=slate_pos,
                            group_ids=tuple(g for g in self.group_id for _ in range(repeat)))


def _group_batch_view(scorer, features, cfg, group_ids):
    if (not isinstance(scorer,ConditionedTokenScorer) or features.ndim != 5 or
            not features.shape[1] or features.shape[0] != len(group_ids) or
            features.shape[3:] != (cfg.chunk_size,cfg.d_model)):
        raise ValueError('Grouped raw-token features must be [group,batch,chunks,chunk_size,d_model]')
    scorer._indices(group_ids,features.device)
    return _GroupBatchView(scorer,tuple(g for g in group_ids for _ in range(features.shape[1])))


def sweep_group_batch(scorer, features, cfg, *, group_ids, sample_temp):
    """One existing SSA decision sweep over group×batch, with a shared geometry.

    Greedy membership matches independent per-group sweeps. Sampled mode uses the
    existing distribution with batched RNG order, not the separate-loop RNG order.
    Different capacities/windows require separate calls; no budget is selected.
    """
    from .thesis_ssa import sweep_groups
    view = _group_batch_view(scorer,features,cfg,group_ids)
    flat = features.flatten(0,1)
    merged, = sweep_groups((view,),(flat,),(cfg,),sample_temp=sample_temp)
    B = features.shape[1]
    return tuple(merged.rows(slice(i*B,(i+1)*B)) for i in range(features.shape[0]))


def validate_group_memberships(memberships, cfg, *, groups, batch, chunks, device):
    """Validate source admission/eviction trajectories without evaluating a scorer."""
    from ..ssa_parallel import Membership, decide_from, live_mem, replay
    if len(memberships) != groups:
        raise ValueError('Require one membership per group')
    E = max(chunks-cfg.window_chunks-live_mem(cfg),0)
    for m in memberships:
        fields = ('residents','valid','cands','keep','decisions')
        if (not isinstance(m,Membership) or any(not isinstance(getattr(m,k),torch.Tensor) or
                getattr(m,k).device != device or
                getattr(m,k).dtype != (torch.bool if k == 'valid' else torch.long) for k in fields) or
                m.decisions.shape != (batch,E)):
            raise ValueError('Membership geometry, dtype or device differs from grouped features/config')
        expected = replay(batch,chunks,cfg,device,decide_from(m.decisions))
        if any(not torch.equal(getattr(m,k),getattr(expected,k)) for k in fields):
            raise ValueError('Membership geometry/trajectory differs from the supplied config replay')


def replay_group_batch(scorer, features, memberships, cfg, *, group_ids, detach_inputs,
                       tile_rows=None, checkpoint_tiles=False):
    """Exact raw scores [group,batch,decision,slate], optionally tiled/checkpointed.

    This does not choose score normalization, STE, soft-survival, or recovery loss.
    Embedding-gradient detachment is an explicit required caller choice. Full
    trajectories are checked against the existing admission/eviction replay;
    this eager validation is not a CUDA-graph capture path.

    Shared raw features may be [batch,chunks,C,d], avoiding a group-expanded
    feature/gradient allocation. Group-specific [group,batch,chunks,C,d] remains
    supported. tile_rows bounds scorer rows (batch × decision) per group, not
    optimizer microbatches. Checkpoint gathers too, so their activations are not
    retained across tiles. None preserves the existing dense reference path.
    """
    from torch.utils.checkpoint import checkpoint
    from ..ssa_parallel import batched_scorer, cat_memberships, live_mem
    if (type(checkpoint_tiles) is not bool or
            (tile_rows is not None and (type(tile_rows) is not int or tile_rows < 1)) or
            (checkpoint_tiles and tile_rows is None)):
        raise ValueError('Require positive tile_rows for checkpoint_tiles, or dense None/False')
    shared = features.ndim == 4
    grouped = features[None].expand(len(group_ids),-1,-1,-1,-1) if shared else features
    view = _group_batch_view(scorer,grouped,cfg,group_ids)
    if type(detach_inputs) is not bool or len(memberships) != grouped.shape[0]:
        raise ValueError('Require one membership per group and an explicit input-gradient policy')
    G,B,T = grouped.shape[:3]
    E = max(T-cfg.window_chunks-live_mem(cfg),0)
    validate_group_memberships(memberships,cfg,groups=G,batch=B,chunks=T,device=features.device)
    feats = features.detach() if detach_inputs else features
    if not E:
        return features.new_empty(G,B,0,live_mem(cfg)+1)
    if tile_rows is None:
        merged = cat_memberships(list(memberships))
        grouped = feats[None].expand(G,-1,-1,-1,-1) if shared else feats
        return batched_scorer(view,grouped.flatten(0,1),merged,cfg).view(G,B,E,-1)

    Ml,w = live_mem(cfg),cfg.window_chunks
    def tile(f, cands, group_id, start, end):
        # Every loop-dependent value is an explicit checkpoint argument.
        rows = torch.arange(start,end,device=f.device)
        batch,decision = rows//E,rows%E
        ids = cands[batch,decision]
        res,cand = f[batch[:,None],ids[:,:Ml]],f[batch[:,None],ids[:,Ml:]]
        window = Ml+decision[:,None]+1+torch.arange(w,device=f.device)[None]
        win = f[batch[:,None],window]
        positions = ids.float()/1024. if scorer.base.posf is not None else None
        return scorer(res,cand,win,slate_pos=positions,group_ids=(group_id,)*(end-start))

    groups = []
    for g,mem in enumerate(memberships):
        f = feats if shared else feats[g]
        outputs = []
        for start in range(0,B*E,tile_rows):
            args = (f,mem.cands,group_ids[g],start,min(start+tile_rows,B*E))
            outputs.append(checkpoint(tile,*args,use_reentrant=False,preserve_rng_state=True)
                           if checkpoint_tiles and torch.is_grad_enabled() else tile(*args))
        groups.append(torch.cat(outputs).view(B,E,Ml+1))
    return torch.stack(groups)
