"""Reader-only LR changes with a pinned reference and preserved parent Adam state."""
import copy
import json
from .config import fingerprint

VERSION='ssa-reader-lr-20261010-v1'


def make_ablation(reference_config,reader_lr_scale,*,wandb_name=None,
                  parent_checkpoint=None,reference_parent_config_identity=None):
    from .matched_continuation import EXTENSION,validate_config,validate_parent
    if 'reader_lr_ablation' in reference_config['protocol']:
        raise ValueError('Ablation requires the original reference configuration')
    validate_config(reference_config)
    cfg=copy.deepcopy(reference_config)
    cfg['protocol']['reader_lr_ablation']=dict(version=VERSION,
        reference_config_identity=fingerprint(reference_config),reader_lr_scale=reader_lr_scale,
        reference_wandb=json.dumps(reference_config['wandb'],sort_keys=True))
    if cfg['protocol']['recipe']==EXTENSION:
        if parent_checkpoint is None or reference_parent_config_identity is None:
            raise ValueError('Extension requires the new LR parent and original prefix identity')
        from .staged_refinement import reader_hash_from_checkpoint
        cfg['protocol']['reader_lr_ablation'].update(
            reference_reader_sha256=reference_config['protocol']['reader_sha256'],
            reference_parent_config_identity=reference_parent_config_identity,
            parent_config_identity=fingerprint(parent_checkpoint['config']))
        cfg['protocol']['reader_sha256']=reader_hash_from_checkpoint(parent_checkpoint)
    elif parent_checkpoint is not None or reference_parent_config_identity is not None:
        raise ValueError('Dynamic parent metadata applies only to the extension')
    cfg['protocol']['refinement']['reader_lr_scale']=reader_lr_scale
    if wandb_name is not None:
        if cfg['wandb'] is None:raise ValueError('Reference has no W&B configuration to rename')
        cfg['wandb']['name']=wandb_name
    validate_config(cfg)
    if parent_checkpoint is not None:validate_parent(parent_checkpoint,cfg)
    return cfg


def validate(cfg):
    from .matched_continuation import RECIPE,EXTENSION,HIGHER,CUED,SELECTIVE,validate_config
    p=cfg['protocol'];spec=p['reader_lr_ablation']
    fields={'version','reference_config_identity','reader_lr_scale','reference_wandb'}
    extension=p['recipe']==EXTENSION
    if extension:fields|={'reference_reader_sha256','reference_parent_config_identity','parent_config_identity'}
    if (not isinstance(spec,dict) or set(spec)!=fields or spec['version']!=VERSION
            or cfg['model']['architecture']!='ssa' or p['recipe'] not in (RECIPE,EXTENSION,HIGHER,CUED,SELECTIVE)
            or type(spec['reader_lr_scale']) not in (float,int) or spec['reader_lr_scale'] not in (.3,1.)
            or p['refinement']['reader_lr_scale']!=spec['reader_lr_scale']):
        raise ValueError('Invalid SSA reader-only LR ablation')
    reference=copy.deepcopy(cfg)
    del reference['protocol']['reader_lr_ablation']
    reference['protocol']['refinement']['reader_lr_scale']=.1
    reference['wandb']=json.loads(spec['reference_wandb'])
    if extension:
        digest=p.get('reader_sha256','')
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Extension requires a pinned new parent reader hash')
        reference['protocol']['reader_sha256']=spec['reference_reader_sha256']
    validate_config(reference)
    if fingerprint(reference)!=spec['reference_config_identity']:
        raise ValueError('Reader LR ablation changed another reference configuration field')
    return spec['reader_lr_scale']


def validate_extension_parent(checkpoint,cfg):
    from .matched_continuation import RECIPE
    from .staged_refinement import reader_hash_from_checkpoint
    parent=checkpoint['config'];spec=cfg['protocol']['reader_lr_ablation']
    if ('reader_lr_ablation' not in parent['protocol'] or parent['protocol']['recipe']!=RECIPE
            or checkpoint['step']!=50 or checkpoint.get('examples')!=3200
            or validate(parent)!=spec['reader_lr_scale']
            or parent['protocol']['reader_lr_ablation']['reference_config_identity']!=spec['reference_parent_config_identity']
            or fingerprint(parent)!=spec['parent_config_identity']
            or reader_hash_from_checkpoint(checkpoint)!=cfg['protocol']['reader_sha256']):
        raise ValueError('Extension parent differs from the completed LR prefix lineage')


def optimizer_scales(optimizer,cfg,*,initialize):
    """Only initialization overrides parent scales; resume must already match."""
    if 'khop_extra_data' in cfg['protocol']:
        from .khop_extra_data import initialize_optimizer_scales
        return initialize_optimizer_scales(optimizer,cfg,initialize)
    if 'khop_haystack' in cfg['protocol']:
        from .khop_haystack import initialize_optimizer_scales
        return initialize_optimizer_scales(optimizer,cfg,initialize)
    if 'reader_lr_ablation' not in cfg['protocol']:return
    scale=validate(cfg)
    from .matched_continuation import EXTENSION
    parent_scale=scale if cfg['protocol']['recipe']==EXTENSION else .1
    expected={role+'_'+kind:(scale if role=='reader' else 1.)
        for role in ('reader','scorer') for kind in ('decay','no_decay')}
    groups=optimizer.param_groups;names=[g.get('group_name') for g in groups]
    if names!=list(expected):
        raise ValueError('Ablation optimizer must retain all four named reader/scorer groups')
    for g in groups:
        wanted=(parent_scale if g['group_name'].startswith('reader_') else 1.) if initialize else expected[g['group_name']]
        if g.get('lr_scale')!=wanted:
            raise ValueError('Loaded optimizer LR scale differs from the pinned parent or resumed ablation')
    if initialize:
        for g in groups:
            if g['group_name'].startswith('reader_'):g['lr_scale']=scale
