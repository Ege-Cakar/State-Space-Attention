"""Retrofit a fresh scorer onto a frozen full-attention Transformer.

The parent is a completed task-trained Transformer. Its reader weights are copied into an SSA reader with the
same blocks (qkv/out, SwiGLU, RMSNorm, tied output head) and no segment bias, which the Transformer never had.
The scorer is new, initialized from the run seed, and is the only thing trained: every update is hard (no soft
phase) and learns through the straight-through read and counterfactual recovery. With a memory that never fills
the converted reader reproduces the Transformer's logits (tests/test_scorer_retrofit.py).

A run declares protocol['initialization'] = INITIALIZATION and protocol[KEY] = the marker built by `marker`:
the memory layout, the scorer, and the hash of the converted reader, which every checkpoint is checked against.

A continuation declares protocol['initialization'] = CONTINUATION with the same marker.
Its parent is a finished retrofit run: reader and scorer weights are loaded, the reader stays frozen under the
same hash, and the scorer trains on with a new AdamW state, a new schedule and the hard-update counter at zero
(the sampling temperature starts again at its initial value, as in the refinements of completed pilots).

pilot_config and continuation_config build the two recorded recipes: 1,560 updates of the equal-family pilot, then
6,240 more on the refinement's fresh examples.
"""
import copy

from .continuation import validate_parent as completed_parent
from .scorer_refinement import state_hash

INITIALIZATION = 'completed_finetune_scorer_retrofit_v1'
CONTINUATION = 'completed_scorer_retrofit_continuation_v1'
KEY = 'scorer_retrofit'
VERSION = 'scorer-retrofit-20261119-v1'
RENAME = (('reader.tok_emb.', 'reader.tok.'), ('.attn_norm.', '.n1.'), ('.ffn_norm.', '.n2.'))
SHARED = ('vocab_size', 'n_layers', 'd_model', 'n_heads', 'd_ff', 'dropout', 'rope_theta')
SSA_ONLY = dict(pad_id=0, ste_temp=1., position_mode='original', seg_bias=False, evict_mode='learned',
                evict_delay=0, score_ema=0., score_norm=False, kv_dtype='float32')
FRESH = ('reader.seg',)          # SSA reader parameters with no Transformer source; unused without segment bias
CHUNK = 16


def is_retrofit(cfg):
    return cfg['protocol'].get('initialization') in (INITIALIZATION, CONTINUATION)


def is_continuation(cfg):
    return cfg['protocol'].get('initialization') == CONTINUATION


def marker(*, mem_chunks, window_chunks, chunk_size, scorer, reader_sha256):
    return dict(version=VERSION, mem_chunks=mem_chunks, window_chunks=window_chunks, chunk_size=chunk_size,
                scorer=copy.deepcopy(scorer), reader_sha256=reader_sha256)


def model_config(parent, mark, max_seq_len):
    """The SSA model that reads with the Transformer's weights under the marker's memory layout. `parent` is the
    Transformer's model config or, for a continuation, that SSA model itself."""
    r = parent['reader']; ssa = parent['architecture'] == 'ssa'
    if not ssa and (parent['architecture'] != 'transformer' or r.get('attention_mode', 'standard') != 'standard'
            or r.get('attention_multiplier', 1.) != 1. or r.get('input_conv_width', 0) or r.get('attention_window', 0)):
        raise ValueError('Scorer retrofit requires a plain full-attention Transformer parent')
    reader = dict({k: r[k] for k in SHARED}, **SSA_ONLY, max_seq_len=max_seq_len,
                  **{k: mark[k] for k in ('mem_chunks', 'window_chunks', 'chunk_size')})
    model = dict(architecture='ssa', reader=reader, scorer=copy.deepcopy(mark['scorer']))
    if ssa and model != dict(parent, reader=dict(r, max_seq_len=max_seq_len)):
        raise ValueError('Scorer retrofit requires a plain full-attention Transformer parent, or this retrofit model')
    return model


def convert_state(state):
    """Transformer LocalLM state -> the SSA LocalLM reader's names; values are the same tensors."""
    out = {}
    for name, value in state.items():
        for old, new in RENAME: name = name.replace(old, new)
        out[name] = value
    return out


def load_reader(model, state):
    """Copy a Transformer state into an SSA LocalLM's reader. The scorer keeps its own initialization."""
    result = model.load_state_dict(convert_state(state), strict=False)
    fresh = [k for k in result.missing_keys if not k.startswith('scorer.')]
    if result.unexpected_keys or sorted(fresh) != sorted(FRESH) or any(model.state_dict()[k].any() for k in FRESH):
        raise ValueError('Transformer and SSA reader parameters do not correspond one to one')


def reader_sha256(checkpoint, mark):
    """Hash of the converted reader, as verify_frozen computes it; goes into the marker."""
    from .models import make_model
    parent = checkpoint['config']
    model = make_model(model_config(parent['model'], mark, parent['context']))
    load_reader(model, checkpoint['model'])
    return state_hash(model.reader.state_dict())


def validate_config(cfg):
    protocol, policy = cfg['protocol'], cfg['ssa_training']
    mark = protocol.get(KEY); reader = cfg['model']['reader']
    if (not is_retrofit(cfg) or cfg['stage'] != 'finetune' or cfg['model']['architecture'] != 'ssa'
            or cfg['soft_fraction'] != 0 or protocol.get('optimizer_initialization') != 'fresh_scorer_adamw'
            or not isinstance(mark, dict)
            or set(mark) != {'version', 'mem_chunks', 'window_chunks', 'chunk_size', 'scorer', 'reader_sha256'}
            or mark['version'] != VERSION or reader['seg_bias'] is not False
            or any(reader[k] != mark[k] for k in ('mem_chunks', 'window_chunks', 'chunk_size'))
            or cfg['model']['scorer'] != mark['scorer']
            or policy['recovery'] is None or not policy['read_ste']
            or any(policy['recovery'][k] != mark[k] for k in ('mem_chunks', 'window_chunks', 'chunk_size'))):
        raise ValueError('Scorer retrofit requires hard-only recovery training of a declared layout without segment bias')


def validate_parent(checkpoint, cfg):
    completed_parent(checkpoint)
    validate_config(cfg)
    parent = checkpoint['config']
    if (parent['context'] != cfg['context'] or parent['precision'] != cfg['precision']
            or model_config(parent['model'], cfg['protocol'][KEY], cfg['model']['reader']['max_seq_len']) != cfg['model']
            or (parent['model']['architecture'] == 'ssa') != is_continuation(cfg)):
        raise ValueError('Retrofit model, context or precision differs from its parent')
    if is_continuation(cfg) and (
            parent['protocol'].get('initialization') != INITIALIZATION or parent['protocol'][KEY] != cfg['protocol'][KEY]
            or any(parent[k] != cfg[k] for k in ('global_batch_tokens', 'grad_checkpoint', 'ssa_training', 'seed'))
            or any(cfg['optimizer'][k] != v for k, v in parent['optimizer'].items()
                   if k not in ('lr', 'warmup_steps', 'min_lr_ratio'))):
        raise ValueError('Retrofit continuation requires a finished retrofit run with the same marker, seed, batch, '
                         'recovery and optimizer settings')


def load_parent(model, checkpoint, cfg):
    if is_continuation(cfg): model.load_state_dict(checkpoint['model'], strict=True)   # reader and trained scorer
    else: load_reader(model, checkpoint['model'])
    if state_hash(model.reader.state_dict()) != cfg['protocol'][KEY]['reader_sha256']:
        raise ValueError('Converted reader differs from the retrofit protocol')


def configure_trainable(model, cfg):
    if is_retrofit(cfg):
        model.requires_grad_(False)
        model.scorer.requires_grad_(True)       # the reader forward stays differentiable; its mode is untouched


def verify_frozen(model, cfg):
    if not is_retrofit(cfg):
        return
    if (any(p.requires_grad or p.grad is not None for p in model.reader.parameters())
            or any(not p.requires_grad for p in model.scorer.parameters())
            or state_hash(model.reader.state_dict()) != cfg['protocol'][KEY]['reader_sha256']):
        raise ValueError('Frozen reader changed or the scorer-only gradient contract was violated')


def pilot_marker(reference, layout, reader_sha256):
    """The marker of layout (M, w) with the reference pilot's scorer (2 layers, width 640), newly initialized."""
    M, w = layout
    return marker(mem_chunks=M, window_chunks=w, chunk_size=CHUNK, scorer=reference['model']['scorer'], reader_sha256=reader_sha256)


def pilot_config(reference, parent_model, reader_sha256, layout):
    """The equal-family pilot recipe (`reference`: that pilot's run config) with the declared changes: the retrofit
    initialization, no soft updates, and the layout in the model and in the recovery argument snapshot. The caller
    sets the W&B name."""
    cfg = copy.deepcopy(reference)
    if cfg['max_steps'] != 1560 or cfg['seed'] != 100 or cfg['context'] != 8192 or cfg['soft_fraction'] != .4:
        raise ValueError('Expected the original completed-pretraining SSA pilot recipe')
    mark = pilot_marker(reference, layout, reader_sha256)
    cfg.update(micro_batch_size=1, checkpoint_every=10, soft_fraction=0, model=model_config(parent_model, mark, cfg['context']))
    cfg['protocol'].update(initialization=INITIALIZATION, optimizer_initialization='fresh_scorer_adamw',
                           family_recovery_quota=True, task_recovery_diagnostics=True, **{KEY: mark})
    cfg['ssa_training']['recovery'].update(mem_chunks=mark['mem_chunks'], window_chunks=mark['window_chunks'])
    return cfg


def continuation_config(parent, data):
    """A finished 1,560-update retrofit run's config with the declared changes: the continuation initialization,
    6,240 updates on `data` (the refinement's 399,360 fresh examples), warm-up over 624 updates to 1e-4, cosine to 0.
    The caller sets the W&B name."""
    opt = parent['optimizer']
    if (parent['protocol'].get('initialization') != INITIALIZATION or parent['max_steps'] != 1560 or parent['seed'] != 100
            or parent['soft_fraction'] != 0 or (opt['lr'], opt['min_lr_ratio']) != (1e-4, 0.) or parent['retain_checkpoints'] is not True):
        raise ValueError('Expected a finished 1,560-update scorer-retrofit pilot config')
    cfg = copy.deepcopy(parent)
    cfg.update(max_steps=6240, data=data)
    cfg['optimizer']['warmup_steps'] = 624
    cfg['protocol'].update(initialization=CONTINUATION, additional_budget='399360_examples_6240_updates',
                           data_mode='all-fresh', phase_order='balanced_624_936_4680_updates_all_hard', readout_updates=[1560, 6240])
    return cfg
