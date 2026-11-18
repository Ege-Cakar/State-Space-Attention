"""One explicit, fingerprint-pinned change to the existing hard continuation."""
import copy
import json
from .config import fingerprint

KEY='slot_bias_ablation'
VERSION='ssa-slot-bias-off-training-20261012-v1'


def make_ablation(reference,*,wandb_name=None):
    from .fresh_continuation import validate_config
    validate_config(reference)
    if (KEY in reference['protocol'] or reference['model']['architecture']!='ssa'
            or reference['model']['reader']['seg_bias'] is not True
            or reference['protocol']['fresh_data']['kind']!='higher'):
        raise ValueError('Requires the bias-on SSA higher-hop continuation')
    cfg=copy.deepcopy(reference)
    cfg['model']['reader']['seg_bias']=False
    cfg['protocol'][KEY]=dict(version=VERSION,reference_config_identity=fingerprint(reference),
        reference_wandb=json.dumps(reference['wandb'],sort_keys=True))
    if wandb_name is not None:
        if cfg['wandb'] is None:raise ValueError('No reference W&B configuration')
        cfg['wandb']['name']=wandb_name
    reference_config(cfg)
    return cfg


def reference_config(cfg):
    from .fresh_continuation import RECIPE,validate_config
    mark=cfg['protocol'][KEY]
    if (not isinstance(mark,dict) or set(mark)!={'version','reference_config_identity','reference_wandb'}
            or mark['version']!=VERSION or cfg['model']['architecture']!='ssa'
            or cfg['model']['reader']['seg_bias'] is not False
            or cfg['protocol']['recipe']!=RECIPE or cfg['protocol']['fresh_data']['kind']!='higher'):
        raise ValueError('Invalid slot-bias training ablation')
    reference=copy.deepcopy(cfg);del reference['protocol'][KEY]
    reference['model']['reader']['seg_bias']=True
    reference['wandb']=json.loads(mark['reference_wandb'])
    current=copy.deepcopy(cfg['wandb'])
    if isinstance(current,dict) and isinstance(reference['wandb'],dict):
        current['name']=reference['wandb'].get('name')
    if current!=reference['wandb']:raise ValueError('Only the W&B run name may change')
    validate_config(reference)
    if fingerprint(reference)!=mark['reference_config_identity']:
        raise ValueError('Slot-bias ablation changed another reference setting')
    return reference
