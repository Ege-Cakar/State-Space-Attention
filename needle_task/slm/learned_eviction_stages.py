"""DCP / DMS post-training chain: the post-training chain of the 2K-pretrained full-attention Transformer with the
model swapped for the learned-eviction Transformer.

Stages and their references (the configs of that Transformer's stages): pilot 1,560 updates from the
pretrained Transformer, mixed 6,240, then the k-hop tranches original 440, fresh 440 and extra880 880, i.e. 9,560.
Declared changes from each reference: the model (transformer_dcp / transformer_dms with its eviction settings), the
W&B name, this marker, and the removal of the protocol fields that pin the Transformer chain's own parents
(LINEAGE); the run pins each parent by SHA256 instead and validate_parent checks it is the previous stage of the same
chain. Everything else is the reference's: data and order, objective, optimizer, LR schedule, and the recipe markers
that select a fresh or preserved AdamW (pilot and mixed fresh, the k-hop tranches preserved). The eviction schedules
run on the cumulative update count, prior + step. One more declared change: each micro-batch row
(micro-batch 1) is trimmed of its right padding before the forward. The Transformer's runs padded every row to 8,192 tokens;
for the valid tokens the computation is the same up to kernel numerics (causal attention, padding has no targets), only
the dropout draws differ, and the quadratic DCP/DMS terms cost ~28% as much (mixed rows average 3,196 tokens).
"""
import copy
import json

from .config import fingerprint

KEY = 'learned_eviction'                 # both strings are part of the recorded run configs
VERSION = 'learned-eviction-20261113-v1'
STAGES = ('pilot', 'mixed', 'original', 'fresh', 'extra880')
PRIOR = dict(pilot=0, mixed=1560, original=7800, fresh=8240, extra880=8680)
STEPS = dict(pilot=1560, mixed=6240, original=440, fresh=440, extra880=880)
LINEAGE = ('lr_history_match', 'khop_extra_data', 'reader_sha256', 'parent_config_identity')
METHODS = ('dcp', 'dms')


def is_learned(cfg):
    return KEY in cfg['protocol']


def make_config(reference, method, eviction, stage, name):
    if method not in METHODS or stage not in STAGES:
        raise ValueError('Unknown learned-eviction method or stage')
    if reference['model']['architecture'] != 'transformer' or reference['max_steps'] != STEPS[stage]:
        raise ValueError(f'Reference is not the full-attention Transformer\'s {stage} config')
    cfg = copy.deepcopy(reference); p = cfg['protocol']
    for key in LINEAGE:
        p.pop(key, None)
    cfg['model'] = dict(architecture='transformer_' + method, reader=copy.deepcopy(reference['model']['reader']),
                        eviction=copy.deepcopy(eviction))
    if cfg['wandb'] is not None:
        cfg['wandb']['name'] = name
    p[KEY] = dict(version=VERSION, method=method, stage=stage, prior_updates=PRIOR[stage], trim_padding=True,
                  reference_config_json=json.dumps(reference, sort_keys=True))
    return cfg


def validate_config(cfg):
    m = cfg['protocol'].get(KEY)
    if not isinstance(m, dict) or set(m) != {'version', 'method', 'stage', 'prior_updates', 'trim_padding',
                                              'reference_config_json'}:
        raise ValueError('Learned-eviction marker needs version, method, stage, prior_updates, trim_padding, reference')
    if m['version'] != VERSION or m['stage'] not in STAGES or m['prior_updates'] != PRIOR[m['stage']]:
        raise ValueError('Unknown learned-eviction version or stage offset')
    reference = json.loads(m['reference_config_json'])
    expected = make_config(reference, m['method'], cfg['model'].get('eviction'), m['stage'], (cfg['wandb'] or {}).get('name'))
    if fingerprint(expected) != fingerprint(cfg) or cfg['max_steps'] != STEPS[m['stage']]:
        raise ValueError('Learned-eviction stage differs from its reference beyond the declared changes')
    return m


def validate_parent(checkpoint, cfg):
    """pilot: the pretrained Transformer the reference started from (same reader); later stages: the completed
    previous stage of the same chain (same model, method and settings)."""
    m = validate_config(cfg); parent = checkpoint['config']
    if m['stage'] == 'pilot':
        a, b = (dict(c['model']['reader']) for c in (parent, cfg))
        for r in (a, b):
            r.pop('max_seq_len', None)
        if parent['stage'] != 'pretrain' or parent['model']['architecture'] != 'transformer' or a != b:
            raise ValueError('The pilot starts from the pretrained Transformer with the same reader')
        return
    previous = STAGES[STAGES.index(m['stage']) - 1]
    pm = parent['protocol'].get(KEY)
    if (not isinstance(pm, dict) or pm.get('stage') != previous or pm.get('method') != m['method']
            or pm.get('version') != VERSION or parent['model'] != cfg['model'] or parent['stage'] != 'finetune'
            or checkpoint['step'] != checkpoint['total_steps'] or checkpoint['step'] != parent['max_steps']
            or checkpoint['window_rows'] != 0 or any(s['recovery_buffer'] for s in checkpoint['rank_states'])):
        raise ValueError(f'The {m["stage"]} stage needs the completed {previous} stage of the same chain')
    validate_config(parent)


def trims_padding(cfg):
    return is_learned(cfg) and cfg['protocol'][KEY]['trim_padding'] is True


def update_offset(cfg):
    return cfg['protocol'][KEY]['prior_updates'] if is_learned(cfg) else None


def validate_corpus(corpus, cfg):
    """The reference's own fresh-data declaration (identity, size, task counts), where it has one."""
    spec = cfg['protocol'].get('fresh_data')
    if spec is None:
        return
    from collections import Counter
    from .mix import _records
    if (corpus.identity != spec['corpus_identity'] or corpus.manifest['examples'] != spec['examples']
            or Counter(row.get('task') for row in _records(corpus)) != spec['task_counts']):
        raise ValueError('Fresh corpus differs from the reference declaration')


def validate_optimizer_scales(optimizer, cfg):
    """Refinement stages keep the baseline's two unit-scale reader groups (pilot: the plain two groups)."""
    groups = optimizer['param_groups'] if isinstance(optimizer, dict) else optimizer.param_groups
    names = [g.get('group_name') for g in groups]
    if names not in ([None, None], ['reader_decay', 'reader_no_decay']) or any(g.get('lr_scale', 1.) != 1. for g in groups):
        raise ValueError('Learned-eviction optimizer must keep the baseline unit-scale groups')
