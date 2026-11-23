"""Component ablations of SSA post-training.

Each arm is the equal-family 1,560-update pilot with ONE change, pinned by
protocol['rebuttal_ablation'] = {version, arm, reference_config_identity, reference_values}.
reference_config() restores the recorded original values and must reproduce the pinned reference
fingerprint, so nothing but the declared change can drift. The two score-mode arms change the
model, which post-training inherits from the parent: apply_model() re-applies them there.
"""
import copy
import json

from .config import fingerprint

KEY = 'rebuttal_ablation'                        # both strings are part of the recorded run configs
VERSION = 'rebuttal-pilot-ablations-20261106-v1'
ABSENT = '<absent>'
CHANGES = {  # arm -> ((config path, new value), ...); every arm also renames its W&B run
    'no_recovery': ((('ssa_training', 'recovery'), None),
                    (('protocol', 'family_recovery_quota'), False),
                    (('protocol', 'task_recovery_diagnostics'), False)),
    'hard_only': ((('soft_fraction',), 0),),
    'no_ste': ((('ssa_training', 'read_ste'), False), (('ssa_training', 'recovery', 'read_ste'), False)),
    'entry_scores': ((('model', 'scorer', 'mode'), 'entry'),),
    'chunk_scores': ((('model', 'scorer', 'mode'), 'chunk'),),
}


def _get(cfg, path):
    for key in path[:-1]:
        cfg = cfg[key]
    return cfg.get(path[-1], ABSENT)


def _set(cfg, path, value):
    for key in path[:-1]:
        cfg = cfg[key]
    if value == ABSENT:
        cfg.pop(path[-1], None)
    else:
        cfg[path[-1]] = value


def make_ablation(reference, arm, wandb_name):
    if arm not in CHANGES or KEY in reference['protocol'] or reference['model']['architecture'] != 'ssa':
        raise ValueError('Unknown ablation arm or unsupported reference')
    cfg = copy.deepcopy(reference)
    original = [_get(cfg, path) for path, _ in CHANGES[arm]]
    for path, value in CHANGES[arm]:
        _set(cfg, path, value)
    cfg['wandb']['name'] = wandb_name
    cfg['protocol'][KEY] = dict(version=VERSION, arm=arm, reference_config_identity=fingerprint(reference),
        reference_values=json.dumps(dict(values=original, wandb=reference['wandb']), sort_keys=True))
    reference_config(cfg)
    return cfg


def arm(cfg):
    return cfg['protocol'][KEY]['arm'] if KEY in cfg['protocol'] else None


def reference_config(cfg):
    """Validate the marker and the declared change; return the reconstructed reference."""
    mark = cfg['protocol'][KEY]
    if (not isinstance(mark, dict) or set(mark) != {'version', 'arm', 'reference_config_identity', 'reference_values'}
            or mark['version'] != VERSION or mark['arm'] not in CHANGES):
        raise ValueError('Invalid ablation marker')
    changes = CHANGES[mark['arm']]
    if any(_get(cfg, path) != value for path, value in changes):
        raise ValueError('Ablation arm does not carry its declared change')
    saved = json.loads(mark['reference_values'])
    ref = copy.deepcopy(cfg)
    del ref['protocol'][KEY]
    for (path, _), value in zip(changes, saved['values']):
        _set(ref, path, value)
    ref['wandb'] = saved['wandb']
    if fingerprint(ref) != mark['reference_config_identity']:
        raise ValueError('Ablation arm differs from its reference beyond the declared change')
    return ref


def apply_model(cfg):
    """Re-apply a score-mode arm's model change after post-training inherits the parent model."""
    for path, value in CHANGES.get(arm(cfg), ()):
        if path[0] == 'model':
            if _get(cfg, path) not in (ABSENT, value):
                raise ValueError('Inherited model already carries a different scorer mode')
            _set(cfg, path, value)
