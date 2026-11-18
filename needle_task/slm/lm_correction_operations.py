"""The LM1-corrected post-training objective: answer loss plus context-language loss on text tasks."""
import copy
import math

VARIANT = 'answer-plus-context-language-weight1-20260925-v1'
TEXT_TASKS = {'mkvt', 'niah_single_1', 'niah_single_2', 'niah_single_3',
    'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3', 'niah_multivalue',
    'niah_multiquery', 'vt', 'cwe', 'fwe', 'qa_1', 'qa_2'}


def corrected(cfg):
    cfg = copy.deepcopy(cfg)
    cfg['protocol']['context_language_loss'] = dict(weight=1.,
        tasks=sorted(TEXT_TASKS.intersection(cfg['protocol']['tasks'])), reduction='global_example_mean')
    cfg['protocol']['objective_variant'] = VARIANT
    if cfg.get('wandb') and '-lm1-' not in cfg['wandb']['name']:
        cfg['wandb']['name'] = cfg['wandb']['name'].replace('pt-', 'pt-lm1-', 1)
    return cfg


def require_corrected(cfg):
    from .context_loss import validate_context_loss
    validate_context_loss(cfg)
    if cfg['protocol'] != corrected(cfg)['protocol']:
        raise ValueError('Expected the explicit corrected language-plus-answer objective')


def language_evidence(ck):
    """Require actual text targets and a finite positive text loss in every trained phase."""
    require_corrected(ck['config'])
    phases = {row['phase'] for row in ck['history']}
    if not phases:
        raise ValueError('Context-language preflight has no history')
    for row in ck['history']:
        targets, examples = row.get('context_language_targets'), row.get('context_language_examples')
        contribution, total = row.get('context_language_contribution'), row.get('task_plus_language_loss')
        if (type(targets) is not int or targets < 0 or type(examples) is not int or examples < 0
                or contribution is None or total is None or not math.isfinite(contribution)
                or not math.isfinite(total) or not math.isclose(total,
                    row['supervised_loss']+contribution, rel_tol=1e-7, abs_tol=1e-9)):
            raise ValueError('Context-language metrics or combined objective are inconsistent')
    for phase in phases:
        rows = [row for row in ck['history'] if row['phase'] == phase]
        if (any(row.get('context_language_targets', 0) and
                not math.isfinite(row.get('context_language_loss', float('nan'))) for row in rows)
                or not any(row.get('context_language_targets', 0) > 0 and
                    (row.get('context_language_loss') or 0) > 0 for row in rows)):
            raise ValueError(f'No positive finite context-language preflight evidence in {phase}')
