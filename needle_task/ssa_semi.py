"""Default semi-parallel SSA construction: a reader and a resident-aware token scorer.

Selection and parallel reads use ssa_parallel and experiments.token_train.token_step.
The two modules remain separate to preserve optimizer groups and checkpoint namespaces.
"""
from dataclasses import fields, replace

from .ssa import SSABackbone, SSAConfig, Scorer
from .ssa_parallel import TokenScorer


def build_semi_model(*, scorer_dim=128, scorer_layers=1, scorer_age_gain=0.0,
                     scorer_pos_feats=False, scorer_mode="rescore", device=None, **model_kwargs):
    """Build the actual semi-parallel parameter graph with legacy-exact initialization.

    Old token_train built a hidden scorer, initialized the whole model, then discarded
    that scorer. Replay only that initialization here: its RNG draws determine the
    reader weights, token-scorer weights, and subsequent random stream. The temporary
    module is never registered in the reader, moved to the accelerator, or optimized.
    Ignored model kwargs follow build_ssa_model's factory contract.
    Dropout belongs to the reader only. The scorer consumes raw embeddings and
    uses no dropout in its sweep, batched replay, or recovery credit.
    """
    cfg = SSAConfig(**{f.name: model_kwargs[f.name] for f in fields(SSAConfig)
                       if f.name in model_kwargs})
    reader = SSABackbone(cfg)
    legacy_init = Scorer(cfg)
    reader.apply(reader._init)
    legacy_init.apply(reader._init)
    del legacy_init
    reader = reader.to(device)
    scorer = TokenScorer(replace(cfg, dropout=0.0), dim=scorer_dim, layers=scorer_layers,
                         age_gain=scorer_age_gain, pos_feats=scorer_pos_feats,
                         mode=scorer_mode).to(device)
    return reader, scorer
