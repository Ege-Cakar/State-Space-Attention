"""Explicit hard-phase continuation from a completed task-training checkpoint."""

INITIALIZATION = 'completed_finetune_continuation_v1'


def is_continuation(cfg):
    return cfg['protocol'].get('initialization') == INITIALIZATION


def validate_parent(checkpoint, cfg=None):
    parent = checkpoint['config']
    if (parent['stage'] != 'finetune'
            or checkpoint['step'] != checkpoint['total_steps']
            or checkpoint['step'] != parent['max_steps']
            or checkpoint['window_rows'] != 0
            or any(state['recovery_buffer'] for state in checkpoint['rank_states'])):
        raise ValueError('Continuation requires a completed fine-tune with no pending recovery')
    if cfg is not None:
        fixed = ('model', 'context', 'global_batch_tokens', 'precision', 'grad_checkpoint', 'ssa_training')
        schedule = {'lr', 'warmup_steps', 'min_lr_ratio'}
        if (any(cfg[key] != parent[key] for key in fixed)
                or any(cfg['optimizer'][key] != value for key, value in parent['optimizer'].items()
                       if key not in schedule)):
            raise ValueError('Continuation must preserve model, recovery, batch and optimizer semantics')
