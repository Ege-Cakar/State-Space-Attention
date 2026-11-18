"""Explicit six-arm, sample-matched refinement of completed corrected pilots."""
import copy
from pathlib import Path
import re

INITIALIZATION = 'completed_finetune_staged_refinement_v1'
RECIPE = 'equal-family-staged-scorer-s100-20260927-v1'
ARMS = ('ssa_staged', 'ssa_joint', 'transformer', 'transformer_8k', 'gdn_state_matched', 'hola')
PARENTS = {arm: 'ssa_recovery_off' if arm.startswith('ssa_') else arm for arm in ARMS}


def name_variant(variant):
    """Validate experiment.json's optional name_variant (e.g. 'w2048', 'w576', 'p2048-w576')."""
    if variant is not None and (not isinstance(variant, str)
                                or not re.fullmatch(r'[a-z0-9]+(-[a-z0-9]+)*', variant)):
        raise ValueError('name_variant must be a lowercase, dash-separated label')
    return variant


def run_name(arm, variant=None):
    """Untreated refinement run name; the Transformer window controls recorded a variant."""
    return 'refine-lm1-'+arm+('-'+name_variant(variant) if variant else '')+'-s100'


def eval_job_name(arm, step, variant=None):
    return 'refine-'+(name_variant(variant)+'-' if variant else '')+'eval-'+arm+'-'+str(step)


def make_config(parent, root, arm, *, baseline_lr, data_mode, reader_sha256=None, treatment=None,
                variant=None):
    if arm not in ARMS or data_mode not in ('all-fresh', 'original-prefix') or baseline_lr not in (1e-4, 1e-5):
        raise ValueError('Explicit arm, data mode and baseline learning rate are required')
    protocol = parent['protocol']
    if (parent['stage'] != 'finetune' or parent['family'] != 'multitask'
            or parent['max_steps'] != 1560 or parent['seed'] != 100
            or protocol.get('objective_variant') != 'answer-plus-context-language-weight1-20260925-v1'
            or protocol.get('context_language_loss', {}).get('weight') != 1.
            or protocol.get('loss_reduction') != 'global_example_mean'
            or parent['global_batch_tokens']//parent['context'] != 64):
        raise ValueError('Requires a completed corrected equal-family joint pilot recipe')
    cfg = copy.deepcopy(parent)
    ssa = cfg['model']['architecture'] == 'ssa'
    if ssa != arm.startswith('ssa_'):
        raise ValueError('Arm does not match the pilot architecture')
    cfg.update(data=str(Path(root)/'data/joint-s100'), max_steps=6240, soft_fraction=.1,
               checkpoint_every=10 if ssa else 25, retain_checkpoints=True)
    cfg['optimizer'].update(lr=1e-4 if ssa else baseline_lr, warmup_steps=624, min_lr_ratio=0.)
    cfg['protocol'].update(initialization=INITIALIZATION, recipe=RECIPE,
        optimizer_initialization='fresh_adamw', additional_budget='399360_examples_6240_updates',
        data_mode=data_mode, phase_order='balanced_624_936_4680_updates', readout_updates=[1560, 6240],
        refinement=dict(freeze_reader_steps=1560 if arm == 'ssa_staged' else 0,
                        reader_lr_scale=.1 if ssa else 1., scorer_lr_scale=1.))
    if ssa:
        if not cfg['ssa_training']['recovery'] or not isinstance(reader_sha256, str) or len(reader_sha256) != 64:
            raise ValueError('SSA needs hard recovery and a pinned parent reader hash')
        cfg['ssa_training']['distill_weight'] = 0.
        cfg['protocol']['reader_sha256'] = reader_sha256
        cfg['protocol']['task_recovery_diagnostics'] = True
    if cfg['wandb']:
        cfg['wandb']['name'] = run_name(arm, variant)
    from .study_treatment import apply
    return apply(cfg, treatment)
