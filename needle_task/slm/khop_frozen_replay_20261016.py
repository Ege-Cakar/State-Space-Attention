"""Frozen-scorer replay of the exact original two-tranche k-hop recipe."""
import copy
import json
from .config import fingerprint

KEY='khop_extra_data'
VERSION='khop-frozen-replay-20261016-v1'


def _expected(parent,reference,stage,reader_sha,corpus,name):
    cfg=copy.deepcopy(reference);p=cfg['protocol']
    cfg['ssa_training'].update(read_ste=False,detach_scorer_emb=True,recovery=None,distill_weight=0.)
    p.update(family_recovery_quota=False,task_recovery_diagnostics=False,reader_sha256=reader_sha)
    if stage=='fresh':p.update(parent_config_identity=fingerprint(parent),parent_corpus_identity=corpus)
    p[KEY]=dict(version=VERSION,stage=stage,freeze_scorer=True,parent_config_json=json.dumps(parent,sort_keys=True),
        reference_config_json=json.dumps(reference,sort_keys=True),parent_corpus=corpus)
    if cfg['wandb'] is not None:cfg['wandb']['name']=name
    return cfg


def make_replay(checkpoint,reference,stage,*,wandb_name=None):
    from .staged_refinement import reader_hash_from_checkpoint
    cfg=_expected(checkpoint['config'],reference,stage,reader_hash_from_checkpoint(checkpoint),
        checkpoint['provenance']['corpus'],wandb_name)
    validate_parent(checkpoint,cfg)
    return cfg


def validate_config(cfg):
    from .matched_continuation import validate_config as reference_config,HIGHER
    from .fresh_continuation import RECIPE
    p=cfg['protocol'];m=p[KEY]
    if set(m)!={'version','stage','freeze_scorer','parent_config_json','reference_config_json','parent_corpus'} or m['version']!=VERSION or m['freeze_scorer'] is not True:
        raise ValueError('Unknown frozen replay')
    stage=m['stage'];parent=json.loads(m['parent_config_json']);ref=json.loads(m['reference_config_json'])
    reference_config(ref)
    if (stage not in ('original','fresh') or ref['model']['architecture']!='ssa' or ref['max_steps']!=440
            or ref['model']!=parent['model'] or ref['seed']!=100 or ref['family']!='khop'
            or ref['optimizer']['lr']!=1e-4 or ref['protocol']['refinement']['reader_lr_scale']!=.3
            or ref['ssa_training']['distill_weight']!=0):raise ValueError('Wrong replay reference')
    if stage=='original':
        if parent['family']!='multitask' or parent['max_steps']!=6240 or ref['protocol']['recipe']!=HIGHER:
            raise ValueError('Original replay needs the completed mixed-task parent')
    else:
        if (parent['max_steps']!=440 or parent['protocol'].get(KEY,{}).get('stage')!='original'
                or ref['protocol']['recipe']!=RECIPE):raise ValueError('Fresh replay needs its frozen first tranche')
        validate_config(parent)
    name=cfg['wandb']['name'] if cfg['wandb'] else None
    if cfg!=_expected(parent,ref,stage,p['reader_sha256'],m['parent_corpus'],name):
        raise ValueError('Frozen replay changed another reference setting')
    return parent


def _groups(optimizer,fields):
    groups=optimizer['param_groups'] if isinstance(optimizer,dict) else optimizer.param_groups
    expected={r+'_'+k:fields[r+'_lr_scale'] for r in ('reader','scorer') for k in ('decay','no_decay')}
    if [g.get('group_name') for g in groups]!=list(expected) or any(g.get('lr_scale')!=expected[g['group_name']] for g in groups):
        raise ValueError('Replay optimizer groups or scales differ')
    return groups


def validate_parent(checkpoint,cfg):
    from .continuation import validate_parent as completed
    from .staged_refinement import reader_hash_from_checkpoint
    parent=validate_config(cfg);completed(checkpoint);m=cfg['protocol'][KEY]
    if (checkpoint['config']!=parent or checkpoint['examples']!=parent['max_steps']*64
            or reader_hash_from_checkpoint(checkpoint)!=cfg['protocol']['reader_sha256']
            or checkpoint['provenance']['corpus']!=m['parent_corpus']):raise ValueError('Replay parent differs')
    _groups(checkpoint['optimizer'],parent['protocol']['refinement'])


def initialize_optimizer_scales(optimizer,cfg,initialize):
    parent=validate_config(cfg);target=cfg['protocol']['refinement']
    groups=_groups(optimizer,parent['protocol']['refinement'] if initialize else target)
    if initialize:
        for group in groups:group['lr_scale']=target[group['group_name'].split('_',1)[0]+'_lr_scale']


def validate_optimizer_scales(optimizer,cfg):
    validate_config(cfg);_groups(optimizer,cfg['protocol']['refinement'])
