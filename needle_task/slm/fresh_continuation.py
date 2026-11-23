"""Explicit fresh-corpus hard continuation; parent optimizer state is never rewritten."""
from collections import Counter
import copy
import re
from pathlib import Path
from .config import fingerprint

RECIPE='fresh-hard-continuation-20261011-v1'
FAMILIES=dict(higher='khop',cued='cued_recall',delayed_cue='selective_memory',
              retirement='selective_memory',mkvt='mkvt',ruler='ruler')
SPEC_FIELDS={'kind','data','examples','tasks','task_counts','corpus_identity'}


def is_fresh(cfg):return cfg['protocol'].get('recipe')==RECIPE


def _digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _validate_spec(spec):
    from .prepare import RULER_TASKS
    if not isinstance(spec,dict) or set(spec)!=SPEC_FIELDS or spec['kind'] not in FAMILIES:
        raise ValueError('Fresh continuation needs a complete explicit task/data specification')
    tasks=spec['tasks'];counts=spec['task_counts'];n=spec['examples']
    if (type(n) is not int or n<64 or n%64 or not isinstance(tasks,list) or not tasks
            or any(not isinstance(t,str) for t in tasks) or len(tasks)!=len(set(tasks))
            or not isinstance(counts,dict) or set(counts)!=set(tasks)
            or any(type(v) is not int or v<1 for v in counts.values()) or sum(counts.values())!=n
            or not isinstance(spec['data'],str) or not Path(spec['data']).is_absolute()
            or not _digest(spec['corpus_identity'])):
        raise ValueError('Explicit fresh counts, tasks, path or corpus identity are invalid')
    allowed=set(RULER_TASKS) if spec['kind']=='ruler' else {FAMILIES[spec['kind']]}
    if not set(tasks)<=allowed:raise ValueError('Fresh task names differ from the selected family')


def _config(parent,spec,reader_sha,parent_corpus):
    cfg=copy.deepcopy(parent);ssa=cfg['model']['architecture']=='ssa'
    cfg.update(data=spec['data'],family=FAMILIES[spec['kind']],max_steps=spec['examples']//64,soft_fraction=0.)
    cfg['optimizer'].update(lr=1e-4,warmup_steps=0,min_lr_ratio=1.)
    cfg['protocol']=dict(initialization='completed_finetune_staged_refinement_v1',recipe=RECIPE,
        optimizer_initialization='preserved_adamw',loss_reduction='global_example_mean',budget_unit='input_tokens',
        data_mode='fresh_once',unique_training_examples=spec['examples'],tasks=copy.deepcopy(spec['tasks']),
        task_example_weights=copy.deepcopy(spec['task_counts']),refinement=copy.deepcopy(parent['protocol']['refinement']),
        family_recovery_quota=parent['protocol'].get('family_recovery_quota',False),task_recovery_diagnostics=ssa,
        parent_config_identity=fingerprint(parent),parent_corpus_identity=parent_corpus,
        reader_sha256=reader_sha,fresh_data=copy.deepcopy(spec))
    if spec['kind'] in ('mkvt','ruler'):
        cfg['protocol']['context_language_loss']=dict(weight=1.,tasks=copy.deepcopy(spec['tasks']),reduction='global_example_mean')
    return cfg


def make_config(parent_checkpoint,spec,*,wandb_name=None):
    from .staged_refinement import reader_hash_from_checkpoint
    _validate_spec(spec)
    cfg=_config(parent_checkpoint['config'],spec,reader_hash_from_checkpoint(parent_checkpoint),
        parent_checkpoint['provenance']['corpus'])
    if wandb_name is not None:
        if cfg['wandb'] is None:raise ValueError('Parent has no W&B configuration to rename')
        cfg['wandb']['name']=wandb_name
    validate_parent(parent_checkpoint,cfg)
    return cfg


def validate_config(cfg):
    if 'slot_bias_ablation' in cfg['protocol']:
        from .slot_bias_ablation import reference_config
        reference_config(cfg);return
    if 'khop_extra_data' in cfg['protocol']:
        from .khop_extra_data import validate_config as extra
        return extra(cfg)
    if 'lr_history_match' in cfg['protocol']:
        from .lr_history_match import validate_config as replay
        return replay(cfg)
    if 'baseline_lr_ablation' in cfg['protocol']:
        from .baseline_lr_ablation import validate_config as replay_config
        return replay_config(cfg)
    p=cfg['protocol'];spec=p['fresh_data'];_validate_spec(spec)
    ssa=cfg['model']['architecture']=='ssa'
    expected_scales=dict(freeze_reader_steps=0,reader_lr_scale=.3 if ssa else 1.,scorer_lr_scale=1.)
    fields={'initialization','recipe','optimizer_initialization','loss_reduction','budget_unit','data_mode',
        'unique_training_examples','tasks','task_example_weights','refinement','family_recovery_quota',
        'task_recovery_diagnostics','parent_config_identity','parent_corpus_identity','reader_sha256','fresh_data'}
    text=spec['kind'] in ('mkvt','ruler')
    if text:fields.add('context_language_loss')
    if (not is_fresh(cfg) or set(p)!=fields or p['initialization']!='completed_finetune_staged_refinement_v1'
            or cfg['stage']!='finetune' or cfg['total_tokens'] is not None or cfg['family']!=FAMILIES[spec['kind']]
            or cfg['data']!=spec['data'] or cfg['max_steps']*64!=spec['examples'] or cfg['soft_fraction']!=0
            or cfg['global_batch_tokens']!=64*cfg['context'] or cfg['data_order']!='stored'
            or cfg['optimizer']['lr']!=1e-4 or cfg['optimizer']['warmup_steps']!=0 or cfg['optimizer']['min_lr_ratio']!=1
            or p['refinement']!=expected_scales or p['family_recovery_quota']!=ssa or p['task_recovery_diagnostics']!=ssa
            or p['optimizer_initialization']!='preserved_adamw' or p['loss_reduction']!='global_example_mean'
            or p['budget_unit']!='input_tokens' or p['data_mode']!='fresh_once'
            or p['unique_training_examples']!=spec['examples'] or p['tasks']!=spec['tasks']
            or p['task_example_weights']!=spec['task_counts']
            or any(not _digest(p[k]) for k in ('parent_config_identity','parent_corpus_identity','reader_sha256'))
            or p['parent_corpus_identity']==spec['corpus_identity']):
        raise ValueError('Fresh continuation changed its pinned schedule, objective or optimization contract')
    if ssa and (cfg['ssa_training']['distill_weight']!=0 or not cfg['ssa_training']['recovery']):
        raise ValueError('Fresh SSA continuation requires recovery and excludes distillation')
    if text and p['context_language_loss']!=dict(weight=1.,tasks=spec['tasks'],reduction='global_example_mean'):
        raise ValueError('Text tasks require the historical answer-plus-context weight-one objective')


def validate_parent(checkpoint,cfg):
    if 'slot_bias_ablation' in cfg['protocol']:
        from .slot_bias_ablation import reference_config
        return validate_parent(checkpoint,reference_config(cfg))
    if 'khop_extra_data' in cfg['protocol']:
        from .khop_extra_data import validate_parent as extra
        return extra(checkpoint,cfg)
    if 'lr_history_match' in cfg['protocol']:
        from .lr_history_match import validate_parent as replay
        return replay(checkpoint, cfg)
    if 'baseline_lr_ablation' in cfg['protocol']:
        from .baseline_lr_ablation import validate_parent as replay_parent
        return replay_parent(checkpoint,cfg)
    from .continuation import validate_parent as completed_parent
    from .matched_continuation import HIGHER,CUED,SELECTIVE
    from .staged_refinement import reader_hash_from_checkpoint
    validate_config(cfg);completed_parent(checkpoint)
    parent=checkpoint['config'];spec=cfg['protocol']['fresh_data'];kind=spec['kind']
    if kind not in ('mkvt','ruler'):
        recipe=HIGHER if kind=='higher' else CUED if kind=='cued' else SELECTIVE
        if (parent['protocol'].get('recipe')!=recipe or checkpoint['step']!=440
                or checkpoint.get('examples')!=28160 or parent['family']!=FAMILIES[kind]
                or (recipe==SELECTIVE and parent['protocol'].get('variant')!=kind)):
            raise ValueError('Atomic continuation requires its completed corresponding task endpoint')
    if (spec['data']==parent['data'] or (parent['model']['architecture']=='ssa'
            and (parent['ssa_training']['distill_weight']!=0 or parent['protocol'].get('study_treatment')=='distill'))):
        raise ValueError('Fresh continuation must use new data and a non-distillation parent')
    expected=_config(parent,spec,reader_hash_from_checkpoint(checkpoint),checkpoint['provenance']['corpus'])
    expected['wandb']=cfg['wandb']
    if cfg!=expected:raise ValueError('Fresh continuation changed another pinned parent setting')
    validate_optimizer_scales(checkpoint['optimizer'],cfg)


def validate_optimizer_scales(optimizer,cfg):
    from . import learned_eviction_stages as learned
    if learned.is_learned(cfg):
        return learned.validate_optimizer_scales(optimizer,cfg)
    if 'khop_haystack' in cfg['protocol']:
        from .khop_haystack import validate_optimizer_scales as haystack
        return haystack(optimizer,cfg)
    if 'khop_extra_data' in cfg['protocol']:
        from .khop_extra_data import validate_optimizer_scales as extra
        return extra(optimizer,cfg)
    if 'lr_history_match' in cfg['protocol']:
        from .lr_history_match import validate_optimizer_scales as replay
        return replay(optimizer,cfg)
    if not is_fresh(cfg):return
    validate_config(cfg)
    roles=('reader','scorer') if cfg['model']['architecture']=='ssa' else ('reader',)
    expected={role+'_'+kind:cfg['protocol']['refinement'][role+'_lr_scale'] for role in roles for kind in ('decay','no_decay')}
    groups=optimizer['param_groups'] if isinstance(optimizer,dict) else optimizer.param_groups
    if ([g.get('group_name') for g in groups]!=list(expected)
            or any(g.get('lr_scale')!=expected[g['group_name']] for g in groups)):
        raise ValueError('Loaded continuation optimizer groups or LR scales differ; no state was repaired')


def validate_corpus(corpus,cfg):
    from . import learned_eviction_stages as learned
    if learned.is_learned(cfg):
        return learned.validate_corpus(corpus,cfg)
    if 'khop_haystack' in cfg['protocol']:
        from .khop_haystack import validate_corpus as haystack
        return haystack(corpus,cfg)
    if not is_fresh(cfg):return
    from .mix import _records
    validate_config(cfg);spec=cfg['protocol']['fresh_data'];rows=_records(corpus)
    if (corpus.identity!=spec['corpus_identity'] or corpus.manifest['examples']!=spec['examples']
            or Counter(row.get('task') for row in rows)!=spec['task_counts']):
        raise ValueError('Fresh corpus must exactly cover the declared exposure without wrapping')

    kind=spec['kind']
    if kind in ('mkvt','ruler'):return
    for row,a,b in zip(rows,corpus.offsets[:-1],corpus.offsets[1:]):
        prompt=row.get('prompt','');answer=row.get('completion','');n=int(b-a)
        if (not isinstance(prompt,str) or not isinstance(answer,str)
                or row.get('prompt_length')!=len(prompt) or n!=len(prompt)+len(answer)):
            raise ValueError('Atomic record framing differs from encoded length')
        if kind=='higher':
            valid=re.fullmatch(r'\^(4|8|16)[abcd]{256}\?=',prompt) and len(answer)==256
        else:
            valid=row.get('total_length')==n and n in (2048,4096,8192)
            if kind=='cued':
                valid=valid and row.get('payload_length')==128 and row.get('update_value_length')==8 and len(answer)==160
                valid=valid and re.fullmatch(r'\^(?P<cue>[4-7])(?:[4-7]=[abcd]{128}\$){4}(?:[0-3]=[abcd]{8}\$){4,}~*\?(?P=cue)0123=',prompt)
            else:
                records=row.get('output_records',[])
                valid=valid and row.get('benchmark')==kind and len(answer)==44 and len(records)==4
                valid=valid and all(r.get('source_end',0)-r.get('source_start',0)==11 for r in records)
        if not valid:raise ValueError('Atomic corpus differs from its declared variant, width or context contract')
