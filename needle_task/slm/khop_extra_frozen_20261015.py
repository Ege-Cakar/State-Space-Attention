"""Pinned low-LR extra data, with an explicitly frozen-policy SSA arm."""
import copy
import json
import math
from .config import fingerprint

KEY = 'khop_extra_data'
VERSION = 'khop-extra-frozen-20261015-v1'


def _expected(parent, spec, reader_sha, corpus, name):
    from .fresh_continuation import _config
    cfg = _config(parent, spec, reader_sha, corpus)
    cfg['optimizer']['lr'] = parent['optimizer']['lr']
    cfg['checkpoint_every'] = 10 if parent['model']['architecture'] == 'ssa' else 20
    if cfg['model']['architecture'] == 'ssa':
        cfg['ssa_training'].update(read_ste=False, detach_scorer_emb=True, recovery=None, distill_weight=0.)
        cfg['protocol'].update(family_recovery_quota=False, task_recovery_diagnostics=False)
    if cfg['wandb'] is not None: cfg['wandb']['name'] = name
    cfg['protocol'][KEY] = dict(version=VERSION, parent_config_json=json.dumps(parent,sort_keys=True),
        freeze_scorer=cfg['model']['architecture']=='ssa')
    return cfg


def make_config(checkpoint, spec, *, wandb_name=None):
    from .staged_refinement import reader_hash_from_checkpoint
    cfg = _expected(checkpoint['config'],spec,reader_hash_from_checkpoint(checkpoint),
                    checkpoint['provenance']['corpus'],wandb_name)
    validate_parent(checkpoint,cfg)
    return cfg


def validate_config(cfg):
    from .fresh_continuation import _validate_spec
    p=cfg['protocol']; marker=p[KEY]; spec=p['fresh_data']; _validate_spec(spec)
    if set(marker)!={'version','parent_config_json','freeze_scorer'} or marker['version']!=VERSION:
        raise ValueError('Unknown extra-data protocol')
    parent=json.loads(marker['parent_config_json']); ssa=parent['model']['architecture']=='ssa'
    if (parent['model']['architecture'] not in ('ssa','transformer') or marker['freeze_scorer']!=ssa
            or parent['max_steps']!=440 or parent['family']!='khop' or parent['seed']!=100
            or parent['protocol'].get('recipe')!='fresh-hard-continuation-20261011-v1'
            or spec['kind']!='higher' or spec['examples']!=56320 or spec['tasks']!=['khop']
            or spec['task_counts']!={'khop':56320} or spec['data']==parent['data']
            or spec['corpus_identity']==p['parent_corpus_identity']
            or not math.isclose(parent['optimizer']['lr']*parent['protocol']['refinement']['reader_lr_scale'],3e-5)
            or parent['protocol']['refinement']['freeze_reader_steps']!=0):
        raise ValueError('Extra-data parent, budget, task or reader LR differs')
    name=cfg['wandb']['name'] if cfg['wandb'] else None
    if cfg!=_expected(parent,spec,p['reader_sha256'],p['parent_corpus_identity'],name):
        raise ValueError('Extra-data continuation changed another parent setting')
    return parent


def validate_parent(checkpoint,cfg):
    from .continuation import validate_parent as completed
    from .staged_refinement import reader_hash_from_checkpoint
    parent=validate_config(cfg); completed(checkpoint)
    if (checkpoint['config']!=parent or checkpoint['examples']!=28160
            or checkpoint['provenance']['corpus']!=cfg['protocol']['parent_corpus_identity']
            or reader_hash_from_checkpoint(checkpoint)!=cfg['protocol']['reader_sha256']):
        raise ValueError('Extra-data parent checkpoint differs')
    validate_optimizer_scales(checkpoint['optimizer'],cfg)


def validate_optimizer_scales(optimizer,cfg):
    validate_config(cfg); fields=cfg['protocol']['refinement']
    roles=('reader','scorer') if cfg['model']['architecture']=='ssa' else ('reader',)
    expected={r+'_'+k:fields[r+'_lr_scale'] for r in roles for k in ('decay','no_decay')}
    groups=optimizer['param_groups'] if isinstance(optimizer,dict) else optimizer.param_groups
    if ([g.get('group_name') for g in groups]!=list(expected)
            or any(g.get('lr_scale')!=expected[g['group_name']] for g in groups)):
        raise ValueError('Preserved optimizer groups or LR scales differ')
