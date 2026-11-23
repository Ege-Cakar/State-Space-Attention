"""Fresh-Adam refinement with a reader freeze determined by completed updates."""
import hashlib
import json
import math
import re

import torch
from .matched_continuation import is_matched, validate_config as matched_config, validate_parent as matched_parent

from .continuation import validate_parent as completed_parent
from .study_treatment import expected_weight

INITIALIZATION = 'completed_finetune_staged_refinement_v1'


def is_refinement(cfg):
    return cfg['protocol'].get('initialization') == INITIALIZATION


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def reader_hash_from_checkpoint(checkpoint):
    state = {k.removeprefix('reader.'): v for k, v in checkpoint['model'].items() if k.startswith('reader.')}
    if not state:
        raise ValueError('Checkpoint has no reader state')
    return state_hash(state)


def validate_config(cfg):
    from . import learned_eviction_stages as learned
    if learned.is_learned(cfg):
        return learned.validate_config(cfg)
    if 'khop_extra_data' in cfg['protocol']:
        from .khop_extra_data import validate_config as extra
        return extra(cfg)
    if 'lr_history_match' in cfg['protocol']:
        from .lr_history_match import validate_config as replay
        return replay(cfg)
    if is_matched(cfg):
        return matched_config(cfg)
    protocol = cfg['protocol']; fields = protocol.get('refinement')
    if (not is_refinement(cfg) or cfg['stage'] != 'finetune' or cfg['family'] != 'multitask'
            or not 0 < cfg['soft_fraction'] < 1 or protocol.get('optimizer_initialization') != 'fresh_adamw'
            or not isinstance(fields, dict)
            or set(fields) != {'freeze_reader_steps', 'reader_lr_scale', 'scorer_lr_scale'}):
        raise ValueError('Refinement requires an explicit fresh optimizer and soft/hard multitask schedule')
    freeze = fields['freeze_reader_steps']
    if (type(freeze) is not int or not 0 <= freeze < cfg['max_steps']
            or any(type(fields[k]) not in (int, float) or not math.isfinite(fields[k]) or fields[k] <= 0
                   for k in ('reader_lr_scale', 'scorer_lr_scale'))):
        raise ValueError('Invalid refinement freeze or learning-rate scale')
    if cfg['model']['architecture'] == 'ssa':
        policy = cfg['ssa_training']
        if (not re.fullmatch('[0-9a-f]{64}', protocol.get('reader_sha256', ''))
                or policy['distill_weight'] != expected_weight(cfg) or policy['recovery'] is None or not policy['read_ste']):
            raise ValueError('SSA refinement requires a reader hash, task loss and hard recovery')
    elif freeze != 0 or fields['reader_lr_scale'] != 1 or fields['scorer_lr_scale'] != 1:
        raise ValueError('Baseline refinement requires freeze zero and unit learning-rate scales')


def validate_parent(checkpoint, cfg):
    from . import learned_eviction_stages as learned
    if learned.is_learned(cfg):
        return learned.validate_parent(checkpoint, cfg)
    if 'khop_extra_data' in cfg['protocol']:
        from .khop_extra_data import validate_parent as extra
        return extra(checkpoint,cfg)
    if 'lr_history_match' in cfg['protocol']:
        from .lr_history_match import validate_parent as replay
        return replay(checkpoint, cfg)
    if is_matched(cfg):
        return matched_parent(checkpoint, cfg)
    completed_parent(checkpoint)
    validate_config(cfg)
    parent = checkpoint['config']; protocol = parent['protocol']
    if (parent['family'] != 'multitask' or parent['soft_fraction'] != .4
            or protocol.get('loss_reduction') != 'global_example_mean'
            or protocol.get('context_language_loss', {}).get('weight') != 1.):
        raise ValueError('Refinement requires a completed corrected multitask pilot')
    fixed = ('model', 'family', 'seed', 'context', 'global_batch_tokens', 'precision', 'grad_checkpoint')
    objectives = ('tasks', 'task_example_weights', 'loss_reduction', 'context_language_loss', 'objective_variant')
    if (any(cfg[k] != parent[k] for k in fixed)
            or any(cfg['protocol'].get(k) != protocol.get(k) for k in objectives)
            or any(cfg['optimizer'][k] != v for k, v in parent['optimizer'].items()
                   if k not in ('lr', 'warmup_steps', 'min_lr_ratio'))):
        raise ValueError('Refinement changed the pilot model, objective, batch, precision or optimizer contract')
    expected = parent['ssa_training']
    if cfg['model']['architecture'] == 'ssa':
        expected = dict(expected, distill_weight=expected_weight(cfg))
        if reader_hash_from_checkpoint(checkpoint) != cfg['protocol']['reader_sha256']:
            raise ValueError('Parent reader hash differs from the refinement protocol')
    if cfg['ssa_training'] != expected:
        raise ValueError('Refinement changed the pilot recovery or annealing contract')


def configure_trainable(model, cfg, completed_steps):
    if is_refinement(cfg) and cfg['model']['architecture'] == 'ssa':
        active = completed_steps >= cfg['protocol']['refinement']['freeze_reader_steps']
        model.reader.requires_grad_(active)
        frozen = cfg['protocol'].get('khop_extra_data',{}).get('freeze_scorer',False)
        model.scorer.requires_grad_(not frozen)
        if frozen:
            for p in model.scorer.parameters(): p.grad = None
        if not active:
            for p in model.reader.parameters():
                p.grad = None
        # Do not alter train/eval mode: original dropout and scorer derivatives remain active.


def optimizer_groups(model, cfg, decay_names):
    fields = cfg['protocol']['refinement']; opt = cfg['optimizer']
    roles = ['reader', 'scorer'] if cfg['model']['architecture'] == 'ssa' else ['reader']
    groups = [dict(params=[], group_name=f'{role}_{kind}', lr_scale=fields[f'{role}_lr_scale'],
                   weight_decay=opt['weight_decay'] if kind == 'decay' else 0.)
              for role in roles for kind in ('decay', 'no_decay')]
    for name, p in model.named_parameters():
        role = name.split('.', 1)[0]
        if role not in roles:
            raise ValueError(f'Unknown refinement parameter owner: {name}')
        skip = (name not in decay_names if decay_names is not None else
                getattr(p, '_no_weight_decay', False) or (opt['decay'] == 'matrix' and p.ndim < 2))
        groups[2*roles.index(role)+int(skip)]['params'].append(p)
    return groups


def checkpoint_state(model, cfg, completed_steps):
    if not is_refinement(cfg):
        return None
    fields = cfg['protocol']['refinement']
    result = dict(fields, optimizer_initialization=cfg['protocol']['optimizer_initialization'])
    if cfg['model']['architecture'] == 'ssa' and completed_steps <= fields['freeze_reader_steps']:
        result['reader_sha256'] = state_hash(model.reader.state_dict())
        if result['reader_sha256'] != cfg['protocol']['reader_sha256']:
            raise ValueError('Frozen reader changed before the unfreeze boundary')
        if any(p.grad is not None for p in model.reader.parameters()):
            raise ValueError('Frozen reader accumulated gradients before the unfreeze boundary')
    return result


def freeze_boundary(cfg, completed_steps):
    return is_refinement(cfg) and completed_steps == cfg['protocol']['refinement']['freeze_reader_steps']


def _norm(values):
    return float(torch.linalg.vector_norm(torch.stack([v.detach().float().norm() for v in values]))) if values else 0.


def before_update(model, cfg):
    if not is_refinement(cfg) or cfg['model']['architecture'] != 'ssa':
        return {}, []
    stats = {f'{name}_preclip_grad_norm': _norm([p.grad for p in module.parameters() if p.grad is not None])
             for name, module in [('reader', model.reader), ('scorer', model.scorer)]}
    stats['reader_frozen'] = not any(p.requires_grad for p in model.reader.parameters())
    return stats, [p.detach().clone() for p in model.scorer.parameters()]


def after_update(model, optimizer, stats, before):
    if before:
        stats['scorer_update_norm'] = _norm([p.detach()-q for p, q in zip(model.scorer.parameters(), before)])
        stats.update({g['group_name'].split('_', 1)[0]+'_lr': g['lr'] for g in optimizer.param_groups})
    return stats
