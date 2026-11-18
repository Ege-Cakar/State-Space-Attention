"""Explicit task-loss refinement of a scorer with an immutable completed-pilot reader."""
import hashlib
import json
import re

import torch

from needle_task.slm.continuation import validate_parent as completed_parent

INITIALIZATION = 'completed_finetune_scorer_refinement_v1'
RECIPE = 'mkvt-frozen-task-loss-s100-20260925-v1'


def is_refinement(cfg):
    return cfg['protocol'].get('initialization') == INITIALIZATION


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def reader_hash_from_checkpoint(checkpoint):
    state = {k.removeprefix('reader.'): v for k, v in checkpoint['model'].items()
             if k.startswith('reader.')}
    if not state:
        raise ValueError('Checkpoint has no reader state')
    return state_hash(state)


def validate_config(cfg):
    protocol, policy = cfg['protocol'], cfg['ssa_training']
    if (not is_refinement(cfg) or protocol.get('recipe') != RECIPE
            or cfg['stage'] != 'finetune' or cfg['family'] != 'mkvt'
            or cfg['model']['architecture'] != 'ssa' or cfg['soft_fraction'] != .1
            or protocol.get('optimizer_initialization') != 'fresh_scorer_adamw'
            or not re.fullmatch('[0-9a-f]{64}', protocol.get('reader_sha256', ''))
            or policy['distill_weight'] != 0 or policy['recovery'] is None
            or not policy['read_ste']):
        raise ValueError('Frozen-reader refinement requires explicit task-only soft/hard recovery training')


def validate_parent(checkpoint, cfg=None):
    completed_parent(checkpoint)
    parent = checkpoint['config']
    if parent['model']['architecture'] != 'ssa' or parent['family'] != 'multitask':
        raise ValueError('Scorer refinement requires a completed joint SSA pilot')
    if cfg is not None:
        validate_config(cfg)
        fixed = ('context', 'global_batch_tokens', 'precision', 'grad_checkpoint')
        if (any(cfg[k] != parent[k] for k in fixed)
                or cfg['ssa_training'] != dict(parent['ssa_training'], distill_weight=0.)
                or any(cfg['optimizer'][k] != parent['optimizer'][k]
                       for k in ('betas', 'weight_decay', 'eps', 'clip_norm', 'decay'))):
            raise ValueError('Frozen refinement changed the pilot batch, precision, recovery or optimizer contract')
        if reader_hash_from_checkpoint(checkpoint) != cfg['protocol']['reader_sha256']:
            raise ValueError('Parent reader hash differs from the frozen-reader protocol')


def configure_trainable(model, cfg):
    if is_refinement(cfg):
        model.requires_grad_(False)
        model.scorer.requires_grad_(True)
        # Keep the ordinary reader forward differentiable and preserve its train/eval mode.


def verify_frozen(model, cfg):
    if not is_refinement(cfg):
        return
    if (any(p.requires_grad or p.grad is not None for p in model.reader.parameters())
            or any(not p.requires_grad for p in model.scorer.parameters())
            or state_hash(model.reader.state_dict()) != cfg['protocol']['reader_sha256']):
        raise ValueError('Frozen reader changed or scorer-only gradient contract was violated')
