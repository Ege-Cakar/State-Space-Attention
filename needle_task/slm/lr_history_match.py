"""Baseline-only replay of the SSA backbone learning-rate history; source_identity is provenance only."""
import copy
import hashlib
import json
from pathlib import Path
from .config import fingerprint

KEY = 'lr_history_match'
VERSION = 'final-lr-history-20261013-v1'
STAGES = {'mixed': (6240, 624, 0., 1e-5), 'original': (440, 20, 1., 3e-5),
          'fresh': (440, 0, 1., 3e-5)}


def source_identity():
    root = Path(__file__).parent
    return fingerprint({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))})


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _expected(reference, spec, reader_sha):
    cfg = copy.deepcopy(reference)
    cfg['optimizer']['lr'] = STAGES[spec['stage']][3]
    cfg['protocol']['reader_sha256'] = reader_sha
    if 'parent_config_identity' in cfg['protocol']:
        cfg['protocol']['parent_config_identity'] = spec['parent_config_identity']
    name = json.loads(spec['wandb_name_json'])
    if name is not None:
        if cfg['wandb'] is None: raise ValueError('Reference has no W&B configuration to rename')
        cfg['wandb']['name'] = name
    cfg['protocol'][KEY] = copy.deepcopy(spec)
    return cfg


def make_config(reference, parent_checkpoint, reference_parent_config_identity, *, stage, wandb_name=None):
    from .staged_refinement import reader_hash_from_checkpoint
    if stage not in STAGES: raise ValueError('Unknown LR-history stage')
    spec = dict(version=VERSION, stage=stage, source_identity=source_identity(),
                reference_config_json=json.dumps(reference, sort_keys=True),
                reference_config_identity=fingerprint(reference),
                reference_parent_config_identity=reference_parent_config_identity,
                parent_config_identity=fingerprint(parent_checkpoint['config']), wandb_name_json=json.dumps(wandb_name))
    cfg = _expected(reference, spec, reader_hash_from_checkpoint(parent_checkpoint))
    validate_parent(parent_checkpoint, cfg)
    return cfg


def validate_config(cfg):
    from . import staged_refinement, matched_continuation, fresh_continuation
    spec = cfg['protocol'][KEY]
    fields = {'version', 'stage', 'source_identity', 'reference_config_json', 'reference_config_identity',
              'reference_parent_config_identity', 'parent_config_identity', 'wandb_name_json'}
    if (not isinstance(spec, dict) or set(spec) != fields or spec['version'] != VERSION
            or spec['stage'] not in STAGES or not _digest(spec['source_identity'])
            or cfg['model'].get('architecture') not in ('transformer', 'gdn_state_matched', 'hola')
            or any(not _digest(spec[k]) for k in ('reference_config_identity', 'reference_parent_config_identity', 'parent_config_identity'))):
        raise ValueError('Invalid pinned final LR-history replay')
    reference = json.loads(spec['reference_config_json']); p = reference['protocol']; stage = spec['stage']
    name = json.loads(spec['wandb_name_json'])
    if name is not None and not isinstance(name, str): raise ValueError('Declared W&B name must be a string')
    steps, warmup, minimum, _ = STAGES[stage]
    if (any(k in p for k in (KEY, 'baseline_lr_ablation', 'reader_lr_ablation'))
            or fingerprint(reference) != spec['reference_config_identity']
            or reference['max_steps'] != steps or reference['optimizer']['lr'] != 1e-4
            or reference['optimizer']['warmup_steps'] != warmup or reference['optimizer']['min_lr_ratio'] != minimum
            or reference['global_batch_tokens'] != reference['context'] * 64 or reference['seed'] != 100
            or p['refinement'] != dict(freeze_reader_steps=0, reader_lr_scale=1., scorer_lr_scale=1.)
            or (stage == 'mixed' and (matched_continuation.is_matched(reference) or reference['soft_fraction'] != .1))
            or (stage == 'original' and p.get('recipe') != matched_continuation.HIGHER)
            or (stage == 'fresh' and (not fresh_continuation.is_fresh(reference) or p['fresh_data']['kind'] != 'higher'))):
        raise ValueError('LR-history replay requires the original native stage reference')
    staged_refinement.validate_config(reference)
    if (not _digest(cfg['protocol']['reader_sha256'])
            or cfg != _expected(reference, spec, cfg['protocol']['reader_sha256'])):
        raise ValueError('LR-history replay changed another reference setting')
    return reference


def validate_parent(checkpoint, cfg):
    from .staged_refinement import reader_hash_from_checkpoint, validate_parent as native_parent
    reference = validate_config(cfg); spec = cfg['protocol'][KEY]; stage = spec['stage']; parent = checkpoint['config']
    if (fingerprint(parent) != spec['parent_config_identity']
            or reader_hash_from_checkpoint(checkpoint) != cfg['protocol']['reader_sha256']):
        raise ValueError('Actual LR-history parent identity or reader hash changed')
    expected_steps = {'mixed': 1560, 'original': 6240, 'fresh': 440}[stage]
    if checkpoint['step'] != expected_steps or checkpoint.get('examples') != expected_steps * 64:
        raise ValueError('LR-history requires its completed stage-specific parent')
    if stage == 'mixed':
        if (any(k in parent['protocol'] for k in (KEY, 'baseline_lr_ablation', 'reader_lr_ablation'))
                or parent['optimizer']['lr'] != 1e-4 or parent['optimizer']['warmup_steps'] != 156
                or parent['optimizer']['min_lr_ratio'] != 0.):
            raise ValueError('Mixed refinement must reuse the original corrected pilot')
        original_parent = parent
    else:
        expected_stage = 'mixed' if stage == 'original' else 'original'
        if KEY not in parent['protocol'] or parent['protocol'][KEY]['stage'] != expected_stage:
            raise ValueError('Continuation requires the newly trained preceding LR-history stage')
        original_parent = validate_config(parent)
        validate_optimizer_scales(checkpoint['optimizer'], cfg)
    if fingerprint(original_parent) != spec['reference_parent_config_identity']:
        raise ValueError('LR-history parent differs from the original reference lineage')
    native = copy.deepcopy(reference)
    if stage != 'mixed': native['protocol']['reader_sha256'] = reader_hash_from_checkpoint(checkpoint)
    if 'parent_config_identity' in native['protocol']:
        if native['protocol']['parent_config_identity'] != spec['reference_parent_config_identity']:
            raise ValueError('Reference fresh parent identity differs from declared lineage')
        native['protocol']['parent_config_identity'] = fingerprint(original_parent)
    native_parent(dict(checkpoint, config=original_parent), native)


def validate_optimizer_scales(optimizer, cfg):
    validate_config(cfg)
    groups = optimizer['param_groups'] if isinstance(optimizer, dict) else optimizer.param_groups
    if ([g.get('group_name') for g in groups] != ['reader_decay', 'reader_no_decay']
            or any(g.get('lr_scale') != 1. for g in groups)):
        raise ValueError('LR-history must preserve both unit-scale reader Adam groups')
