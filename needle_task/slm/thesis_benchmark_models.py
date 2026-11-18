"""Explicit model factories for historical benchmarks; no experiment presets."""
from dataclasses import dataclass, asdict

from torch import nn

from ..ssa_semi import build_semi_model
from .thesis_backbones import BackboneConfig, ThesisBackboneLM
from .thesis_conditioned_scorer import ConditionedTokenScorer, ConditioningConfig
from .thesis_grouped_ssa import GroupedSSALM, GroupedNativeSSAMixer
from .thesis_ssa import install_native_ssa


@dataclass(frozen=True)
class ScorerConfig:
    dim: int
    layers: int
    age_gain: float
    position_features: bool
    score_norm: bool
    score_ema: float

    def __post_init__(self):
        if (type(self.dim) is not int or self.dim < 1 or type(self.layers) is not int or self.layers < 1
                or type(self.position_features) is not bool or type(self.score_norm) is not bool
                or not 0 <= self.score_ema <= 1):
            raise ValueError('Invalid explicit scorer configuration')


@dataclass(frozen=True)
class ExecutionConfig:
    replay_tile_rows: int | None = None
    reader_query_tile: int | None = None
    checkpoint_tiles: bool = False

    def __post_init__(self):
        for size in (self.replay_tile_rows,self.reader_query_tile):
            if size is not None and (type(size) is not int or size < 1):
                raise ValueError('Execution tile sizes must be positive integers or null')
        if type(self.checkpoint_tiles) is not bool:
            raise ValueError('checkpoint_tiles must be Boolean')
        if self.checkpoint_tiles and self.replay_tile_rows is None:
            raise ValueError('checkpoint_tiles requires an explicit replay_tile_rows')


def mismatch(saved, current, path='extra_state'):
    """Leaf paths where a checkpoint's extra state differs from the model's."""
    if isinstance(saved, dict) and isinstance(current, dict):
        return [line for key in sorted(set(saved) | set(current), key=str)
                for line in mismatch(saved.get(key, '<absent>'), current.get(key, '<absent>'), f'{path}.{key}')]
    return [] if saved == current else [f'{path}: checkpoint {saved!r} != model {current!r}']


def check_extra_state(saved, current, what):
    lines = mismatch(saved, current)
    if lines:
        raise RuntimeError(f'{what} differs from checkpoint: ' + '; '.join(lines))


class GroupedEvaluation(nn.Module):
    """Hard greedy evaluation; the training protocol explicitly selects its phase."""
    def __init__(self, grouped, *, execution=ExecutionConfig()):
        super().__init__()
        if not isinstance(execution,ExecutionConfig):
            raise ValueError('Require an explicit ExecutionConfig')
        self.grouped = grouped
        self.cfg = grouped.cfg
        self.precision_manifest = None
        self.execution = execution

    def get_extra_state(self):
        return dict(precision=self.precision_manifest,execution=asdict(self.execution),kv_dtype=self.cfg.kv_dtype)

    def set_extra_state(self, state):
        state = dict(state)
        state.setdefault('execution',asdict(ExecutionConfig()))
        state.setdefault('kv_dtype','float32')  # Checkpoints predate the storage-precision option.
        check_extra_state(state, self.get_extra_state(), 'Grouped SSA precision/execution policy')

    def forward(self, input_ids, grad_checkpoint=False):
        return self.grouped(input_ids,sample_temp=0.,detach_inputs=True,read_ste=False,
            ste_centered=True,grad_checkpoint=grad_checkpoint,anneal=None,
            preserve_soft_bias=True,**asdict(self.execution)).logits


def build_grouped(*, membership, scorer, backbone=None, execution=ExecutionConfig(), **reader_kwargs):
    """Keep historical SSA initialization and one shared full-width scorer.

    Optional native backbone explicitly supplies its full-attention placeholders.
    SSA replaces those mixers; GDN/MLP weights remain native. The segment-bias
    parameter is shared across SSA layers, as in the existing pure SSA reader.
    """
    if membership not in ('layer','head') or not isinstance(scorer,ScorerConfig):
        raise ValueError('Require layer/head membership and explicit ScorerConfig')
    reader,base = build_semi_model(**reader_kwargs,scorer_dim=scorer.dim,
        scorer_layers=scorer.layers,scorer_age_gain=scorer.age_gain,
        scorer_pos_feats=scorer.position_features,score_norm=scorer.score_norm,
        score_ema=scorer.score_ema)
    cfg = reader.cfg
    layers = tuple(range(cfg.n_layers))
    if backbone is not None:
        if not isinstance(backbone,BackboneConfig) or 'swa' in backbone.layer_types:
            raise ValueError('Native SSA requires an explicit GDN/full placeholder configuration')
        if (backbone.hidden_size != cfg.d_model or len(backbone.layer_types) != cfg.n_layers
                or backbone.vocab_size != cfg.vocab_size or backbone.intermediate_size != cfg.d_ff):
            raise ValueError('Native and SSA reader dimensions disagree')
        layers = tuple(i for i,kind in enumerate(backbone.layer_types) if kind == 'full')
        if not layers:
            raise ValueError('Native SSA requires at least one attention placeholder')
        native = ThesisBackboneLM(backbone)
        mixers = {i:GroupedNativeSSAMixer(reader.blocks[i].attn,layer_idx=i,
                  chunk_size=cfg.chunk_size,window_chunks=cfg.window_chunks,
                  segment_bias=reader.seg if cfg.seg_bias else None) for i in layers}
        reader = install_native_ssa(native,layer_types=tuple(
            'ssa' if kind == 'full' else kind for kind in backbone.layer_types),mixers=mixers)
    heads = tuple(range(cfg.n_heads)) if membership == 'head' else ()
    groups = tuple((i,h) for i in layers for h in (heads or (None,)))
    mapping = tuple(tuple(groups.index((i,h if heads else None)) for h in range(cfg.n_heads))
                    if i in layers else None for i in range(cfg.n_layers))
    condition = ConditioningConfig(layers,heads,'cls','additive',.02)
    grouped = GroupedSSALM(reader,ConditionedTokenScorer(base,condition),cfg=cfg,
                          group_ids=groups,layer_groups=mapping)
    return GroupedEvaluation(grouped,execution=execution)


class LaLTEEvaluation(nn.Module):
    """Original laLTE forward and full manifest in every model checkpoint."""
    def __init__(self, baseline):
        super().__init__()
        self.baseline = baseline
        self.precision_manifest = None

    def get_extra_state(self):
        return dict(model=self.baseline.manifest,precision=self.precision_manifest,
                    evaluation_prefix_policy='uncached_until_window_and_sinks')

    def set_extra_state(self, state):
        check_extra_state(state, self.get_extra_state(), 'laLTE benchmark configuration')

    def output(self, input_ids):
        """Original forward without activation checkpointing.

        The published torchtitan config sets activation_checkpoint.mode="none", and HF
        non-reentrant checkpointing breaks upstream lte.py's compiled backward.
        """
        reader = self.baseline.reader
        if reader.is_gradient_checkpointing:
            reader.gradient_checkpointing_disable()
        return self.baseline(input_ids,use_cache=False)

    def forward(self, input_ids, grad_checkpoint=False):
        if grad_checkpoint:
            raise ValueError('laLTE trains without activation checkpointing; remove --grad-checkpoint from laLTE cells')
        if self.training:
            return self.output(input_ids).logits
        from .thesis_lalte_streaming import LaLTEStreaming
        adapter = LaLTEStreaming(self.baseline,prefix_policy='uncached_until_window_and_sinks')
        return adapter.prefill(input_ids,adapter.new_cache(),return_all_logits=True)


class NativeEvaluation(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.backbone = ThesisBackboneLM(config)
        self.manifest = asdict(config)
        self.precision_manifest = None

    @property
    def reader(self):
        return self.backbone.reader

    def get_extra_state(self):
        return dict(model=self.manifest,precision=self.precision_manifest)

    def set_extra_state(self, state):
        check_extra_state(state, self.get_extra_state(), 'Native benchmark configuration')

    def forward(self, input_ids, grad_checkpoint=False):
        return self.backbone(input_ids,grad_checkpoint=grad_checkpoint)


class HOLAEvaluation(nn.Module):
    def __init__(self, config, *, source_root):
        super().__init__()
        from .thesis_hola import CanonicalHOLA
        self.baseline = CanonicalHOLA(config,source_root=source_root)

    def get_extra_state(self):
        return self.baseline.manifest

    def set_extra_state(self,state):
        check_extra_state(state, self.get_extra_state(), 'Canonical HOLA configuration')

    def forward(self,input_ids,grad_checkpoint=False):
        return self.baseline.uncached_logits(input_ids,grad_checkpoint=grad_checkpoint)
