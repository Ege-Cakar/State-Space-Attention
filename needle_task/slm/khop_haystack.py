"""K-hop inside 8K inputs: one 1,760-update stage pinned to the first tranche of the k-hop post-training.

The k-hop post-training chain was 440 + 440 + 880 updates from the same mixed-task parent. Only the first
tranche (the `reference`, recorded as a replay: SSA under reader_lr_ablation, baselines under
lr_history_match) warmed up and ran SSA's 5 soft updates; the later tranches kept its LR, used no
warmup or soft updates, and preserved AdamW state. One stage with the reference's effective settings
for 1,760 updates therefore matches the chain except for its data. Declared changes from the
reference: the haystack corpus, 1,760 updates (112,640 examples), the 5 soft updates as a fraction of
1,760, the recipe name, the W&B name, and this marker in place of the replay marker. Validation never
re-runs the replay's own (source-pinned) validators; the run pins the reference file instead.

Two later versions reuse that stage, each on a fresh corpus:
  FROM_KHOP: the same stage and recipe, started from a k-hop endpoint (step 880 of its last
    k-hop stage) instead of the mixed-task parent; the endpoint stores the reference's own optimizer
    scales, and its reader hash replaces the parent's.
  CONTINUE: 1,760 more updates of a finished first-version stage, as if that stage were longer: same
    constant learning rate and preserved AdamW, no warmup, no SSA soft updates.
"""
import copy
import json
import math

from .config import fingerprint

KEY = 'khop_haystack'
VERSION = RECIPE = 'khop-haystack-20261107-v1'
FROM_KHOP, CONTINUE = 'khop-haystack-from-khop-20261110-v1', 'khop-haystack-continue-20261110-v1'
KHOP_ENDPOINT_VERSIONS = ('khop-extra-controls-20261016-v1', 'khop-extra-frozen-20261015-v1')  # the last k-hop stage
STEPS, EXAMPLES, SOFT_UPDATES, CONTEXT, ANSWER = 1760, 112640, 5, 8192, 256
LAYOUT = dict(total_tokens=CONTEXT, source_length=256, answer_tokens=ANSWER, hops=[4, 8, 16],
              block='^k{source}', query='?=', placements=['start', 'uniform'], train_placement='alternating',
              uniform_offset='uniform over 0..filler_tokens', filler='khop-haystack-filler')
WRAPPERS = {'ssa': 'reader_lr_ablation', 'baseline': 'lr_history_match'}
PARENT_READER_SCALE = {'reader_lr_ablation': .1, 'lr_history_match': 1.}  # scale stored in the 6,240-update parent


def _wrapper(reference):
    kind = 'ssa' if reference['model']['architecture'] == 'ssa' else 'baseline'
    present = [k for k in WRAPPERS.values() if k in reference['protocol']]
    if present != [WRAPPERS[kind]]:
        raise ValueError('Reference must be the recorded first k-hop tranche replay')
    return present[0]


def _validate_reference(reference):
    from .matched_continuation import HIGHER
    p = reference['protocol']; wrapper = _wrapper(reference); ssa = wrapper == WRAPPERS['ssa']
    reader_lr = reference['optimizer']['lr']*p['refinement']['reader_lr_scale']
    if (p.get('recipe') != HIGHER or reference['max_steps'] != 440 or p['unique_training_examples'] != 28160
            or p['hops'] != [4, 8, 16] or p['sequence_length'] != 256 or p['soft_updates'] != (SOFT_UPDATES if ssa else 0)
            or reference['context'] != CONTEXT or reference['global_batch_tokens'] != 64*CONTEXT
            or reference['optimizer']['warmup_steps'] != 20 or reference['optimizer']['min_lr_ratio'] != 1.
            or not math.isclose(reader_lr, 3e-5) or p['family_recovery_quota'] != ssa
            or (wrapper == 'lr_history_match' and p[wrapper]['stage'] != 'original')
            or (ssa and not reference['ssa_training']['recovery'])):
        raise ValueError('Reference differs from the recorded first k-hop tranche')
    return wrapper


def _expected(reference, data, corpus_identity, name, start=None, reader_sha=None):
    """The stage's config; with `start` (a k-hop endpoint's config) the FROM_KHOP version."""
    wrapper = _validate_reference(reference); ssa = wrapper == WRAPPERS['ssa']
    cfg = copy.deepcopy(reference); p = cfg['protocol']; del p[wrapper]
    cfg.update(data=data, max_steps=STEPS, soft_fraction=SOFT_UPDATES/STEPS if ssa else 0.)
    p.update(recipe=RECIPE, unique_training_examples=EXAMPLES)
    p[KEY] = dict(version=VERSION, reference_config_json=json.dumps(reference, sort_keys=True),
                  corpus_identity=corpus_identity, layout=LAYOUT)
    if start is not None:
        p[KEY].update(version=FROM_KHOP, start_config_json=json.dumps(start, sort_keys=True)); p['reader_sha256'] = reader_sha
    return _rename(cfg, name)


def _continued(stage, data, corpus_identity, name, reader_sha):
    """CONTINUE: a finished stage's config with fresh data, no warmup and no soft updates."""
    cfg = copy.deepcopy(stage); p = cfg['protocol']
    cfg.update(data=data, soft_fraction=0.); cfg['optimizer']['warmup_steps'] = 0
    p.update(soft_updates=0, reader_sha256=reader_sha)
    p[KEY] = dict(version=CONTINUE, stage_config_json=json.dumps(stage, sort_keys=True), corpus_identity=corpus_identity,
                  layout=LAYOUT)
    return _rename(cfg, name)


def _rename(cfg, name):
    if name is not None:
        if cfg['wandb'] is None: raise ValueError('Reference has no W&B configuration to rename')
        cfg['wandb']['name'] = name
    return cfg


def make_config(reference, data, corpus_identity, *, wandb_name=None):
    cfg = _expected(reference, data, corpus_identity, wandb_name)
    validate_config(cfg)
    return cfg


def make_from_khop_config(reference, endpoint, data, corpus_identity, *, wandb_name=None):
    """FROM_KHOP stage from a loaded k-hop endpoint checkpoint."""
    from .staged_refinement import reader_hash_from_checkpoint
    cfg = _expected(reference, data, corpus_identity, wandb_name, endpoint['config'], reader_hash_from_checkpoint(endpoint))
    validate_parent(endpoint, cfg)
    return cfg


def make_continue_config(finished, data, corpus_identity, *, wandb_name=None):
    """CONTINUE stage from a loaded, finished first-version haystack checkpoint."""
    from .staged_refinement import reader_hash_from_checkpoint
    cfg = _continued(finished['config'], data, corpus_identity, wandb_name, reader_hash_from_checkpoint(finished))
    validate_parent(finished, cfg)
    return cfg


def validate_config(cfg):
    """Returns the pinned first-tranche reference."""
    marker = cfg['protocol'][KEY]; version = marker.get('version'); p = cfg['protocol']
    name = cfg['wandb']['name'] if cfg['wandb'] else None
    if version == CONTINUE:
        if set(marker) != {'version', 'stage_config_json', 'corpus_identity', 'layout'} or marker['layout'] != LAYOUT:
            raise ValueError('Unknown k-hop haystack protocol')
        stage = json.loads(marker['stage_config_json']); reference = validate_config(stage)
        if (stage['protocol'][KEY]['version'] != VERSION or cfg['data'] == stage['data']
                or marker['corpus_identity'] == stage['protocol'][KEY]['corpus_identity']):
            raise ValueError('A continuation extends a first haystack stage on fresh data')
        if cfg != _continued(stage, cfg['data'], marker['corpus_identity'], name, p['reader_sha256']):
            raise ValueError('Haystack continuation changed a setting beyond its declared changes')
        return reference
    start = version == FROM_KHOP
    if (version not in (VERSION, FROM_KHOP) or marker['layout'] != LAYOUT
            or set(marker) != {'version', 'reference_config_json', 'corpus_identity', 'layout'} | ({'start_config_json'} if start else set())):
        raise ValueError('Unknown k-hop haystack protocol')
    reference = json.loads(marker['reference_config_json'])
    expected = (_expected(reference, cfg['data'], marker['corpus_identity'], name, json.loads(marker['start_config_json']),
                          p['reader_sha256']) if start else _expected(reference, cfg['data'], marker['corpus_identity'], name))
    if cfg != expected:
        raise ValueError('Haystack stage changed a reference setting beyond its declared changes')
    return reference


def validate_parent(checkpoint, cfg):
    """VERSION: the reference's own 6,240-update mixed-task parent. FROM_KHOP: the k-hop endpoint named in
    the marker (step 880 of its 880-update k-hop stage). CONTINUE: the finished 1,760-update stage. Each
    complete, with the config's reader hash and the expected stored optimizer scales."""
    from .continuation import validate_parent as completed
    from .staged_refinement import reader_hash_from_checkpoint
    reference = validate_config(cfg); completed(checkpoint); wrapper = _wrapper(reference); parent = checkpoint['config']
    version = cfg['protocol'][KEY]['version']; marker = cfg['protocol'][KEY]
    if version == CONTINUE:
        lineage = (checkpoint['step'] == STEPS and checkpoint.get('examples') == EXAMPLES
                   and parent == json.loads(marker['stage_config_json']))
    elif version == FROM_KHOP:
        extra = parent['protocol'].get('khop_extra_data', {})
        lineage = (checkpoint['step'] == 880 and checkpoint.get('examples') == 56320 and parent['family'] == 'khop'
                   and parent == json.loads(marker['start_config_json']) and extra.get('version') in KHOP_ENDPOINT_VERSIONS
                   and parent['optimizer']['lr'] == cfg['optimizer']['lr'])
    else:
        lineage = (checkpoint['step'] == 6240 and checkpoint.get('examples') == 399360 and parent['family'] == 'multitask'
                   and (wrapper != 'lr_history_match' or fingerprint(parent) == reference['protocol'][wrapper]['parent_config_identity']))
    if (not lineage or reader_hash_from_checkpoint(checkpoint) != cfg['protocol']['reader_sha256']
            or any(cfg[k] != parent[k] for k in ('model', 'context', 'global_batch_tokens', 'precision', 'grad_checkpoint', 'ssa_training'))
            or any(cfg['optimizer'][k] != v for k, v in parent['optimizer'].items() if k not in ('lr', 'warmup_steps', 'min_lr_ratio'))):
        raise ValueError('Haystack parent differs from the reference lineage')
    _scales(checkpoint['optimizer'], cfg, parent=True)


def _scales(optimizer, cfg, *, parent):
    reference = validate_config(cfg); fields = cfg['protocol']['refinement']
    roles = ('reader', 'scorer') if cfg['model']['architecture'] == 'ssa' else ('reader',)
    stored = parent and cfg['protocol'][KEY]['version'] == VERSION   # only the mixed-task parent stores other scales
    expected = {r+'_'+k: (PARENT_READER_SCALE[_wrapper(reference)] if stored and r == 'reader' else fields[r+'_lr_scale'])
                for r in roles for k in ('decay', 'no_decay')}
    groups = optimizer['param_groups'] if isinstance(optimizer, dict) else optimizer.param_groups
    if [g.get('group_name') for g in groups] != list(expected) or any(g.get('lr_scale') != expected[g['group_name']] for g in groups):
        raise ValueError('Optimizer groups or LR scales differ from the '+('parent' if parent else 'haystack stage'))
    return groups, expected


def initialize_optimizer_scales(optimizer, cfg, initialize):
    """At initialization the parent's stored scales become the reference's; resume must already match."""
    if not initialize: return _scales(optimizer, cfg, parent=False)
    groups, _ = _scales(optimizer, cfg, parent=True)
    for g in groups: g['lr_scale'] = cfg['protocol']['refinement'][g['group_name'].split('_')[0]+'_lr_scale']
    _scales(optimizer, cfg, parent=False)


def validate_optimizer_scales(optimizer, cfg):
    _scales(optimizer, cfg, parent=False)


def validate_corpus(corpus, cfg):
    """Exactly the declared corpus: 112,640 rows of 8,192 tokens, loss on the last 256, balanced cells."""
    from collections import Counter
    from .mix import _records
    validate_config(cfg); rows = _records(corpus)
    if corpus.identity != cfg['protocol'][KEY]['corpus_identity'] or corpus.manifest['examples'] != EXAMPLES:
        raise ValueError('Haystack corpus differs from the declared corpus')
    if corpus.manifest['tokens'] != EXAMPLES*CONTEXT or (corpus.offsets[1:]-corpus.offsets[:-1] != CONTEXT).any():
        raise ValueError('Every haystack row must be exactly 8,192 tokens')
    labels = corpus.labels.reshape(EXAMPLES, CONTEXT)
    for start in range(0, EXAMPLES, 4096):
        block = labels[start:start+4096]
        if (block[:, :-ANSWER] != -100).any() or (block[:, -ANSWER:] == -100).any():
            raise ValueError('Haystack loss must cover exactly the 256 answer tokens')
    cells = Counter((r['task'], r['haystack']['hops'], r['haystack']['placement']) for r in rows)
    if (sum(n for (t, _, _), n in cells.items() if t == 'khop') != EXAMPLES
            or Counter(p for _, _, p in cells.elements()) != {'start': EXAMPLES//2, 'uniform': EXAMPLES//2}
            or any(r['prompt_length'] != CONTEXT-ANSWER for r in rows)):
        raise ValueError('Haystack corpus cells or prompt framing differ from the declared layout')
