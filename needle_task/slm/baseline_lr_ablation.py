"""Baseline-only peak-LR replay with unchanged native recipes and Adam state; source_identity is provenance only."""
import copy
import hashlib
import json
from pathlib import Path
from .config import fingerprint

VERSION='baseline-lr-20261012-v1'
KEY='baseline_lr_ablation'
PEAK_LR=3e-5


def source_identity():
    root=Path(__file__).parent
    names=('baseline_lr_ablation','matched_continuation','fresh_continuation','staged_refinement','train','config','posttrain')
    return fingerprint({name:hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest() for name in names})


def _digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _expected(reference,spec,reader_sha):
    cfg=copy.deepcopy(reference);cfg['optimizer']['lr']=PEAK_LR
    cfg['protocol']['reader_sha256']=reader_sha
    if 'parent_config_identity' in cfg['protocol']:
        cfg['protocol']['parent_config_identity']=spec['parent_config_identity']
    name=json.loads(spec['wandb_name_json'])
    if name is not None:
        if cfg['wandb'] is None:raise ValueError('Reference has no W&B configuration to rename')
        cfg['wandb']['name']=name
    cfg['protocol'][KEY]=copy.deepcopy(spec)
    return cfg


def make_config(reference_config,parent_checkpoint,reference_parent_config_identity,*,wandb_name=None):
    from .staged_refinement import reader_hash_from_checkpoint
    spec=dict(version=VERSION,source_identity=source_identity(),reference_config_json=json.dumps(reference_config,sort_keys=True),
        reference_config_identity=fingerprint(reference_config),reference_parent_config_identity=reference_parent_config_identity,
        parent_config_identity=fingerprint(parent_checkpoint['config']),wandb_name_json=json.dumps(wandb_name))
    cfg=_expected(reference_config,spec,reader_hash_from_checkpoint(parent_checkpoint))
    validate_parent(parent_checkpoint,cfg)
    return cfg


def validate_config(cfg):
    from .matched_continuation import is_matched,validate_config as native_config
    spec=cfg['protocol'][KEY]
    fields={'version','source_identity','reference_config_json','reference_config_identity',
        'reference_parent_config_identity','parent_config_identity','wandb_name_json'}
    if (not isinstance(spec,dict) or set(spec)!=fields or spec['version']!=VERSION
            or not _digest(spec['source_identity']) or cfg['model']['architecture'] not in ('transformer','hola','gdn_state_matched')
            or any(not _digest(spec[k]) for k in ('reference_config_identity','reference_parent_config_identity','parent_config_identity'))
            or not isinstance(spec['wandb_name_json'],str)):
        raise ValueError('Invalid pinned baseline LR replay')
    reference=json.loads(spec['reference_config_json'])
    if json.loads(spec['wandb_name_json']) is not None and not isinstance(json.loads(spec['wandb_name_json']),str):
        raise ValueError('Declared W&B name must be a string')
    if (KEY in reference['protocol'] or 'reader_lr_ablation' in reference['protocol']
            or not is_matched(reference) or fingerprint(reference)!=spec['reference_config_identity']):
        raise ValueError('Baseline replay requires the original native reference configuration')
    native_config(reference)
    if (not _digest(cfg['protocol']['reader_sha256']) or cfg!=_expected(reference,spec,cfg['protocol']['reader_sha256'])):
        raise ValueError('Baseline LR replay changed another reference setting')
    return reference


def validate_parent(checkpoint,cfg):
    from .matched_continuation import EXTENSION,validate_parent as native_parent
    from .fresh_continuation import is_fresh
    from .staged_refinement import reader_hash_from_checkpoint
    reference=validate_config(cfg);spec=cfg['protocol'][KEY];parent=checkpoint['config']
    later=reference['protocol']['recipe']==EXTENSION or is_fresh(reference)
    if (fingerprint(parent)!=spec['parent_config_identity']
            or reader_hash_from_checkpoint(checkpoint)!=cfg['protocol']['reader_sha256']):
        raise ValueError('Actual replay parent identity or reader hash changed')
    if later:
        if KEY not in parent['protocol']:raise ValueError('Replay continuation requires the newly trained LR parent')
        original_parent=validate_config(parent)
    else:
        if (KEY in parent['protocol'] or parent['family']!='multitask' or checkpoint['step']!=6240
                or checkpoint.get('examples')!=399360
                or reader_hash_from_checkpoint(checkpoint)!=reference['protocol']['reader_sha256']):
            raise ValueError('First replay stage requires the original completed mixed-task parent')
        original_parent=parent
    if fingerprint(original_parent)!=spec['reference_parent_config_identity']:
        raise ValueError('Replay parent differs from the original reference lineage')
    virtual=dict(checkpoint,config=original_parent)
    native=copy.deepcopy(reference);native['protocol']['reader_sha256']=reader_hash_from_checkpoint(checkpoint)
    if 'parent_config_identity' in native['protocol']:
        if reference['protocol']['parent_config_identity']!=spec['reference_parent_config_identity']:
            raise ValueError('Reference fresh parent identity differs from declared lineage')
        native['protocol']['parent_config_identity']=fingerprint(original_parent)
    native_parent(virtual,native)
    validate_optimizer_scales(checkpoint['optimizer'],cfg)


def validate_optimizer_scales(optimizer,cfg):
    if KEY not in cfg['protocol']:return
    validate_config(cfg)
    groups=optimizer['param_groups'] if isinstance(optimizer,dict) else optimizer.param_groups
    if ([g.get('group_name') for g in groups]!=['reader_decay','reader_no_decay']
            or any(g.get('lr_scale')!=1. for g in groups)):
        raise ValueError('Baseline replay must preserve both unit-scale reader Adam groups')
