"""Explicit 50-update, preserved-Adam k-hop continuation; legacy recipes unchanged."""
import copy
from fractions import Fraction
from pathlib import Path
from . import fresh_continuation, khop_haystack
from .reader_lr_ablation import validate as validate_lr_ablation,validate_extension_parent

RECIPE = 'khop-matched50-20261009-v1'
EXTENSION = 'khop-matched390-extension-20261009-v1'
HIGHER = 'khop-n256-h4-8-16-20261009-v1'
CUED = 'cued-recall-updates-20261009-v1'
SELECTIVE = 'selective-memory-20261010-v1'


def is_matched(cfg):
    return fresh_continuation.is_fresh(cfg) or cfg['protocol'].get('recipe') in (RECIPE, EXTENSION, HIGHER, CUED, SELECTIVE, khop_haystack.RECIPE)


def make_config(parent, root, arm, reader_sha):
    cfg = copy.deepcopy(parent)
    ssa = cfg['model']['architecture'] == 'ssa'
    cfg.update(data=str(Path(root)/'data/train'), family='khop', max_steps=50,
        soft_fraction=.1 if ssa else 0., micro_batch_size=1, checkpoint_every=5, retain_checkpoints=True)
    cfg['optimizer'].update(lr=1e-4, warmup_steps=20, min_lr_ratio=1.)
    cfg['protocol'] = dict(initialization='completed_finetune_staged_refinement_v1', recipe=RECIPE,
        optimizer_initialization='preserved_adamw', tasks=['khop'], task_example_weights={'khop':1},
        loss_reduction='global_example_mean', budget_unit='input_tokens', data_mode='fresh_prefix_once',
        refinement=copy.deepcopy(parent['protocol']['refinement']), unique_training_examples=3200,
        reader_sha256=reader_sha, task_recovery_diagnostics=ssa,
        family_recovery_quota=parent['protocol'].get('family_recovery_quota',False))
    if 'study_treatment' in parent['protocol']:
        cfg['protocol']['study_treatment'] = parent['protocol']['study_treatment']
    if cfg['wandb']:
        cfg['wandb']['name'] = 'khop-matched50-'+arm+'-s100'
    return cfg


def make_extension(parent, root, arm, reader_sha):
    if parent['protocol'].get('recipe') != RECIPE or parent['max_steps'] != 50:
        raise ValueError('Extension requires the completed matched50 recipe')
    cfg = copy.deepcopy(parent)
    cfg.update(data=str(Path(root)/'data/train'), max_steps=390, soft_fraction=0.,
        checkpoint_every=10 if cfg['model']['architecture']=='ssa' else 25)
    cfg['optimizer'].update(warmup_steps=0)
    cfg['protocol'].update(recipe=EXTENSION, unique_training_examples=24960,
        reader_sha256=reader_sha, prior_khop_updates=50, data_mode='fresh_contiguous_suffix_once')
    if cfg['wandb']:
        cfg['wandb']['name']='khop-matched390-'+arm+'-s100'
    return cfg


def make_higher(parent, root, arm, reader_sha):
    cfg=make_config(parent,root,arm,reader_sha)
    ssa=cfg['model']['architecture']=='ssa'
    cfg.update(max_steps=440,soft_fraction=5/440 if ssa else 0.,checkpoint_every=10 if ssa else 25)
    cfg['protocol'].update(recipe=HIGHER,unique_training_examples=28160,
        data_mode='fresh_once',sequence_length=256,hops=[4,8,16],prior_khop_updates=0,soft_updates=5 if ssa else 0)
    if cfg['wandb']:cfg['wandb']['name']='khop-n256-h4-8-16-'+arm+'-s100'
    return cfg


def make_cued(parent,root,arm,reader_sha):
    cfg=make_config(parent,root,arm,reader_sha);ssa=cfg['model']['architecture']=='ssa'
    cfg.update(family='cued_recall',max_steps=440,soft_fraction=.1 if ssa else 0.,checkpoint_every=10 if ssa else 25)
    cfg['protocol'].update(recipe=CUED,tasks=['cued_recall'],task_example_weights={'cued_recall':1},
        unique_training_examples=28160,data_mode='fresh_once',sequence_lengths=[2048,4096,8192],
        payload_length=128,updated_keys=4,update_value_length=8,soft_updates=44 if ssa else 0,
        recovery_family='mkvt',objective='answer_only_atomic_cued')
    if cfg['wandb']:cfg['wandb']['name']='cued-recall-updates-'+arm+'-s100'
    return cfg


def make_selective(parent,root,arm,reader_sha,variant,benchmark_sha256):
    cfg=make_config(parent,root,arm,reader_sha);ssa=cfg['model']['architecture']=='ssa'
    cfg.update(family='selective_memory',max_steps=440,soft_fraction=.1 if ssa else 0.,checkpoint_every=10 if ssa else 25)
    cfg['protocol'].update(recipe=SELECTIVE,tasks=['selective_memory'],task_example_weights={'selective_memory':1},
        unique_training_examples=28160,data_mode='fresh_once',sequence_lengths=[2048,4096,8192],
        variant=variant,benchmark_sha256=benchmark_sha256,answer_length=44,output_records=4,
        soft_updates=44 if ssa else 0,recovery_family='mkvt',objective='answer_only_atomic_selective_memory')
    if cfg['wandb']:cfg['wandb']['name']='selective-memory-'+variant+'-'+arm+'-s100'
    validate_config(cfg)
    return cfg


def schedule_fraction(cfg):
    if cfg['protocol'].get('recipe') in (HIGHER,CUED,SELECTIVE,khop_haystack.RECIPE):
        return Fraction(cfg['protocol']['soft_updates'],cfg['max_steps'])
    return cfg['soft_fraction']


def validate_config(cfg):
    from . import learned_eviction_stages as learned
    if learned.is_learned(cfg):
        return learned.validate_config(cfg)
    if khop_haystack.KEY in cfg['protocol']:
        return khop_haystack.validate_config(cfg)
    if 'lr_history_match' in cfg['protocol']:
        from .lr_history_match import validate_config as replay
        return replay(cfg)
    if 'baseline_lr_ablation' in cfg['protocol']:
        from .baseline_lr_ablation import validate_config as replay_config
        return replay_config(cfg)
    if fresh_continuation.is_fresh(cfg):return fresh_continuation.validate_config(cfg)
    ssa = cfg['model']['architecture'] == 'ssa'
    p = cfg['protocol']
    ablation_scale=validate_lr_ablation(cfg) if 'reader_lr_ablation' in p else None
    extension = p.get('recipe') == EXTENSION
    steps, soft, warmup = (390, 0., 0) if extension else (50, .1 if ssa else 0., 20)
    if p.get('recipe')==HIGHER:
        steps,soft,warmup=440,5/440 if ssa else 0.,20
        if (p['unique_training_examples']!=28160 or p['sequence_length']!=256 or p['hops']!=[4,8,16]
                or type(p['soft_updates']) is not int or p['soft_updates']!=(5 if ssa else 0)):
            raise ValueError('Higher-hop task or data budget changed')
    family={CUED:'cued_recall',SELECTIVE:'selective_memory'}.get(p.get('recipe'),'khop')
    if p.get('recipe')==SELECTIVE:
        steps,soft,warmup=440,.1 if ssa else 0.,20
        digest=p.get('benchmark_sha256','')
        if (p.get('variant') not in ('delayed_cue','retirement') or not isinstance(digest,str)
                or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)
                or p.get('unique_training_examples')!=28160 or p.get('sequence_lengths')!=[2048,4096,8192]
                or p.get('answer_length')!=44 or p.get('output_records')!=4
                or p.get('soft_updates')!=(44 if ssa else 0) or p.get('recovery_family')!='mkvt'
                or p.get('objective')!='answer_only_atomic_selective_memory' or p.get('data_mode')!='fresh_once'
                or p.get('family_recovery_quota')!=ssa):
            raise ValueError('Selective-memory task, phase or benchmark identity changed')
    if p.get('recipe')==CUED:
        steps,soft,warmup=440,.1 if ssa else 0.,20
        if (p['unique_training_examples']!=28160 or p['sequence_lengths']!=[2048,4096,8192]
                or p['payload_length']!=128 or p['updated_keys']!=4 or p['update_value_length']!=8
                or p['soft_updates']!=(44 if ssa else 0) or p['recovery_family']!='mkvt'):
            raise ValueError('Cued task, phase or data budget changed')
    scales = dict(freeze_reader_steps=0, reader_lr_scale=ablation_scale if ablation_scale is not None else (.1 if ssa else 1.), scorer_lr_scale=1.)
    if (not is_matched(cfg) or cfg['stage']!='finetune' or cfg['family']!=family
            or cfg['max_steps']!=steps or cfg['soft_fraction']!=soft
            or cfg['global_batch_tokens']//cfg['context']!=64
            or p['tasks']!=[family] or p['task_example_weights']!={family:1}
            or p['loss_reduction']!='global_example_mean' or p.get('context_language_loss') is not None
            or p['optimizer_initialization']!='preserved_adamw' or p['refinement']!=scales
            or cfg['optimizer']['lr']!=1e-4 or cfg['optimizer']['warmup_steps']!=warmup
            or cfg['optimizer']['min_lr_ratio']!=1.):
        raise ValueError('Matched 50-update recipe changed')
    if ssa and not cfg['ssa_training']['recovery']:
        raise ValueError('SSA hard recovery must stay enabled')


def validate_parent(checkpoint, cfg):
    from . import learned_eviction_stages as learned
    if learned.is_learned(cfg):
        return learned.validate_parent(checkpoint, cfg)
    if khop_haystack.KEY in cfg['protocol']:
        return khop_haystack.validate_parent(checkpoint, cfg)
    if 'lr_history_match' in cfg['protocol']:
        from .lr_history_match import validate_parent as replay
        return replay(checkpoint, cfg)
    if 'baseline_lr_ablation' in cfg['protocol']:
        from .baseline_lr_ablation import validate_parent as replay_parent
        return replay_parent(checkpoint,cfg)
    if fresh_continuation.is_fresh(cfg):return fresh_continuation.validate_parent(checkpoint,cfg)
    validate_config(cfg)
    p=checkpoint['config']
    if cfg['protocol']['recipe']==SELECTIVE and (p['family']!='multitask' or checkpoint['step']!=6240
            or checkpoint.get('examples')!=399360):
        raise ValueError('Selective-memory requires the original completed mixed-task parent')
    if cfg['protocol']['recipe'] == EXTENSION and (p['protocol'].get('recipe') != RECIPE or p['max_steps'] != 50):
        raise ValueError('Wrong extension parent')
    if (p['stage']!='finetune' or checkpoint['step']!=checkpoint['total_steps']
            or checkpoint['step']!=p['max_steps'] or checkpoint['window_rows']!=0
            or any(s['recovery_buffer'] for s in checkpoint['rank_states'])):
        raise ValueError('Parent must be complete with no pending recovery')
    refinement=cfg['protocol']['refinement']
    if 'reader_lr_ablation' in cfg['protocol']:
        if cfg['protocol']['recipe']==EXTENSION:validate_extension_parent(checkpoint,cfg)
        else:
            refinement=dict(refinement,reader_lr_scale=.1)
            if cfg['protocol']['recipe']==RECIPE and (p['family']!='multitask'
                    or checkpoint['step']!=6240 or checkpoint.get('examples')!=399360):
                raise ValueError('LR prefix requires the original completed mixed-task parent')
    fixed=('model','context','global_batch_tokens','precision','grad_checkpoint','ssa_training')
    if (any(cfg[k]!=p[k] for k in fixed)
            or refinement!=p['protocol']['refinement']
            or cfg['protocol']['family_recovery_quota']!=p['protocol'].get('family_recovery_quota',False)
            or any(cfg['optimizer'][k]!=v for k,v in p['optimizer'].items() if k not in ('lr','warmup_steps','min_lr_ratio'))):
        raise ValueError('Parent architecture, optimizer, recovery or LR ratio changed')
