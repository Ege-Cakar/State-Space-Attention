"""Retrofit a fresh scorer onto frozen Hugging Face Qwen3.

The reader is Qwen's own weights behind the SSA adapter (qwen_ssa.py): never trained, no segment bias. The scorer
is new, initialized from the run seed, and is the only thing trained. Every update is hard (no soft phase) and
learns through the straight-through read and counterfactual recovery, with the trainer's ordinary update.

A run declares protocol['initialization'] = INITIALIZATION and protocol[KEY] = `marker(...)`: the Hugging Face
model and revision, the memory layout, the scorer, and whether logits are computed at supervised positions only.
There is no parent checkpoint. Checkpoints hold the scorer only, plus the reader's revision and a hash of its
weights that is checked on every resume and at the last update. The weights are read from the Hugging Face cache
named by the QWEN_CACHE_DIR environment variable (not part of the run identity).

A continuation declares protocol['initialization'] = CONTINUATION with the same marker.
Its parent (--init-checkpoint) is a finished first-stage run: its trained scorer is loaded onto the same frozen
reader, and training continues with a new AdamW state, a new schedule and the hard-update counter at zero. The
model, context, batch, precision, recovery, objective and seed must equal the parent's.

supervised_logits: the reader still processes every position through every layer; only the final norm, the
vocabulary projection and the loss are restricted to positions whose next token is supervised. With a
151,936-token vocabulary the full logits are about 2.5 GB per 8K row in bfloat16 before the loss. The option
excludes the context-language loss, which needs logits everywhere.

pilot_config and continuation_config build the two recorded recipes: 1,560 updates on the pilot corpus's RULER rows,
then 6,240 more on the refinement corpus's RULER rows, both re-tokenized for Qwen (qwen_retrofit_data.py).
"""
import copy
import os
from contextlib import contextmanager
from dataclasses import asdict

import torch
from torch import nn
import torch.nn.functional as F

from .scorer_refinement import state_hash

INITIALIZATION = 'hugging_face_qwen3_scorer_retrofit_v1'
CONTINUATION = 'hugging_face_qwen3_scorer_retrofit_continuation_v1'
KEY = 'qwen_retrofit'
VERSION = 'qwen3-scorer-retrofit-20261119-v1'
FIELDS = ('version', 'model', 'revision', 'mem_chunks', 'window_chunks', 'chunk_size', 'scorer', 'supervised_logits')
QWEN3_1P7B = dict(model='Qwen/Qwen3-1.7B-Base', revision='ea980cb0a6c2ae4b936e82123acc929f1cec04c1', parameters=1720574976)
SCORERS = dict(  # parameters at d_model 2048, M = 34 (M = 22 has 7,680 / 20,736 fewer slot embeddings)
    standard=dict(dim=640, layers=2, age_gain=0., pos_feats=False),     # the 400M SSA's main-table scorer: 14,455,040 (0.84% of Qwen)
    large=dict(dim=1792, layers=4, age_gain=0., pos_feats=False))       # 209,302,016 (12.16% of Qwen)


UPDATES, CONTINUED, ROWS = 1560, 6240, 64      # first-stage and second-stage updates, rows per update


def is_qwen(cfg):
    return cfg['protocol'].get('initialization') in (INITIALIZATION, CONTINUATION)


def is_continuation(cfg):
    return cfg['protocol'].get('initialization') == CONTINUATION


def supervised_only(cfg):
    return is_qwen(cfg) and cfg['protocol'][KEY]['supervised_logits']


def marker(*, model, revision, mem_chunks, window_chunks, chunk_size, scorer, supervised_logits):
    return dict(version=VERSION, model=model, revision=revision, mem_chunks=mem_chunks, window_chunks=window_chunks,
                chunk_size=chunk_size, scorer=copy.deepcopy(scorer), supervised_logits=supervised_logits)


class SelectingNorm(nn.Module):
    """The reader's final norm; while `positions` [B, n] is set it normalizes only those positions, so the tied
    vocabulary projection that follows produces [B, n, vocabulary]."""

    def __init__(self, norm):
        super().__init__()
        self.norm, self.positions = norm, None

    def forward(self, x):
        if self.positions is None: return self.norm(x)
        return self.norm(x.gather(1, self.positions[..., None].expand(-1, -1, x.size(-1))))


def build(hf, mark, seed):
    """QwenSSALM over a loaded Qwen3 with the marker's layout and scorer; the scorer is initialized from `seed`."""
    from .qwen_ssa import QwenSSALM
    torch.manual_seed(seed)                               # loading weights may or may not consume random numbers
    model = QwenSSALM(hf, mem_chunks=mark['mem_chunks'], window_chunks=mark['window_chunks'],
                      chunk_size=mark['chunk_size'], scorer=mark['scorer'])
    model.reader.norm = SelectingNorm(model.reader.norm)
    model.reader.train()                                  # the frozen reader's train() puts it in evaluation mode
    return model


def reader_settings(config, mark):
    """cfg['model']['reader'] from a Hugging Face Qwen3 config alone (no weights); make_model checks the result
    against the adapter built from the loaded model."""
    from ..ssa import SSAConfig
    pad = config.pad_token_id if config.pad_token_id is not None else config.eos_token_id
    return asdict(SSAConfig(vocab_size=config.vocab_size, pad_id=pad if isinstance(pad, int) else pad[0],
        max_seq_len=config.max_position_embeddings, n_layers=config.num_hidden_layers, d_model=config.hidden_size,
        n_heads=config.num_attention_heads, d_ff=config.intermediate_size, dropout=0., rope_theta=float(config.rope_theta),
        chunk_size=mark['chunk_size'], mem_chunks=mark['mem_chunks'], window_chunks=mark['window_chunks'], seg_bias=False))


def model_config(model):
    """The cfg['model'] entry that describes a built model: the adapter's SSA settings and the scorer."""
    return dict(architecture='ssa', reader=asdict(model.reader.cfg),
                scorer=dict(dim=model.scorer.inp.out_features, layers=len(model.scorer.blocks),
                            age_gain=float(model.scorer.age_gain) if model.scorer.age_gain is not None else 0.,
                            pos_feats=model.scorer.posf is not None))


def make_model(cfg):
    from transformers import AutoModelForCausalLM
    mark = cfg['protocol'][KEY]
    hf = AutoModelForCausalLM.from_pretrained(mark['model'], revision=mark['revision'], torch_dtype=torch.float32,
                                              cache_dir=os.environ.get('QWEN_CACHE_DIR'))
    model = build(hf, mark, cfg['seed'])
    if model_config(model) != cfg['model']:
        raise ValueError('Run model settings differ from the loaded Qwen3 reader and scorer')
    return model


def pilot_config(reference, reader, scorer, data, context, supervised_logits=False):
    """The first stage: the equal-family pilot's optimizer, eviction sampling, recovery settings, update count and rows
    per update (`reference`: that pilot's run config) on Qwen3-1.7B-Base. reader: reader_settings for the layout;
    scorer: a SCORERS name; data: the Qwen-tokenized RULER training corpus; context: the padded row length, at least
    the longest row. Declared differences from the pilot: the model; RULER rows only (one family, so no family
    recovery quota); no soft updates; reader dropout 0; one row per micro-batch. The caller sets the W&B name."""
    from .prepare import RULER_TASKS
    if (reference['max_steps'], reference['seed'], reference['global_batch_tokens']//reference['context']) != (UPDATES, 100, ROWS):
        raise ValueError('Expected the original completed-pretraining SSA pilot recipe')
    mark = marker(model=QWEN3_1P7B['model'], revision=QWEN3_1P7B['revision'], mem_chunks=reader['mem_chunks'],
                  window_chunks=reader['window_chunks'], chunk_size=reader['chunk_size'], scorer=SCORERS[scorer],
                  supervised_logits=supervised_logits)
    cfg = copy.deepcopy({k: reference[k] for k in ('stage', 'seed', 'max_steps', 'total_tokens', 'optimizer', 'precision',
                                                   'grad_checkpoint', 'retain_checkpoints', 'data_order', 'ssa_training', 'wandb')})
    cfg.update(model=dict(architecture='ssa', reader=reader, scorer=copy.deepcopy(mark['scorer'])), family='ruler',
               data=data, context=context, global_batch_tokens=ROWS*context, soft_fraction=0, micro_batch_size=1,
               checkpoint_every=10)
    cfg['protocol'] = dict(budget_unit='input_tokens', loss_reduction='global_example_mean', tasks=list(RULER_TASKS),
                           recipe='qwen3-ruler-scorer-retrofit-20261119', initialization=INITIALIZATION,
                           optimizer_initialization='fresh_scorer_adamw', **{KEY: mark})
    if not supervised_logits:      # the pilot's objective: answer loss plus the context-language loss on every row
        cfg['protocol']['context_language_loss'] = dict(weight=1., tasks=sorted(RULER_TASKS), reduction='global_example_mean')
    cfg['ssa_training']['recovery'].update(     # the argument snapshot describes this model
        mem_chunks=mark['mem_chunks'], window_chunks=mark['window_chunks'], chunk_size=mark['chunk_size'], seg_bias=False, dropout=0.,
        scorer_dim=mark['scorer']['dim'], scorer_layers=mark['scorer']['layers'],
        **{k: reader[k] for k in ('d_model', 'd_ff', 'n_layers', 'n_heads', 'rope_theta', 'max_seq_len')})
    return cfg


def continuation_config(parent, data):
    """The second stage: a finished first-stage run's config with the declared changes: the continuation
    initialization, 6,240 updates on `data` (the refinement corpus's 99,840 RULER rows, four passes), warm-up over 624
    updates to 1e-4, cosine to 0. The caller sets the W&B name."""
    opt = parent['optimizer']
    if (parent['protocol'].get('initialization') != INITIALIZATION or parent['max_steps'] != UPDATES or parent['seed'] != 100
            or parent['soft_fraction'] != 0 or (opt['lr'], opt['min_lr_ratio']) != (1e-4, 0.) or parent['global_batch_tokens'] != ROWS*parent['context']):
        raise ValueError('Expected a finished 1,560-update Qwen scorer-retrofit first stage')
    cfg = copy.deepcopy(parent)
    cfg.update(max_steps=CONTINUED, data=data)
    cfg['optimizer']['warmup_steps'] = 624
    cfg['protocol'].update(initialization=CONTINUATION, additional_budget='399360_examples_6240_updates',
                           data_mode='fresh_refinement_ruler_rows_4_passes', phase_order='stored_cyclic_all_hard',
                           readout_updates=[UPDATES, CONTINUED])
    return cfg


def validate_config(cfg):
    protocol, policy = cfg['protocol'], cfg['ssa_training']
    mark = protocol.get(KEY); reader = cfg['model']['reader']
    if (not is_qwen(cfg) or cfg['stage'] != 'finetune' or cfg['model']['architecture'] != 'ssa' or cfg['soft_fraction'] != 0
            or protocol.get('optimizer_initialization') != 'fresh_scorer_adamw'
            or not isinstance(mark, dict) or set(mark) != set(FIELDS) or mark['version'] != VERSION
            or any(not isinstance(mark[k], str) or not mark[k] for k in ('model', 'revision'))
            or type(mark['supervised_logits']) is not bool
            or reader['seg_bias'] is not False or reader['dropout'] != 0
            or any(reader[k] != mark[k] for k in ('mem_chunks', 'window_chunks', 'chunk_size'))
            or cfg['model']['scorer'] != mark['scorer']
            or policy['recovery'] is None or not policy['read_ste'] or policy['detach_scorer_emb']
            or any(policy['recovery'][k] != mark[k] for k in ('mem_chunks', 'window_chunks', 'chunk_size'))
            or (mark['supervised_logits'] and 'context_language_loss' in protocol)):
        raise ValueError('Qwen scorer retrofit requires hard-only recovery training with the read straight-through '
                         'estimator, a declared layout without segment bias, and no context-language loss under supervised-only logits')


def validate_parent(checkpoint, cfg):
    """A continuation's parent: a finished first-stage run with the same marker (reader, layout, scorer), model,
    context, batch, precision, recovery, objective and seed; its optimizer may differ only in the schedule."""
    from .continuation import validate_parent as completed
    completed(checkpoint)
    parent, protocol = checkpoint['config'], cfg['protocol']
    if (not is_continuation(cfg) or parent['protocol'].get('initialization') != INITIALIZATION
            or parent['protocol'][KEY] != protocol[KEY] or checkpoint.get(KEY, {}).get('revision') != protocol[KEY]['revision']
            or any(parent[k] != cfg[k] for k in ('model', 'family', 'context', 'global_batch_tokens', 'precision', 'grad_checkpoint',
                                                 'ssa_training', 'seed'))
            or any(parent['protocol'].get(k) != protocol.get(k) for k in ('tasks', 'context_language_loss', 'loss_reduction',
                                                                          'budget_unit', 'optimizer_initialization'))
            or any(cfg['optimizer'][k] != v for k, v in parent['optimizer'].items() if k not in ('lr', 'warmup_steps', 'min_lr_ratio'))):
        raise ValueError('A Qwen retrofit continuation requires a finished first-stage run with the same reader, layout, '
                         'scorer, batch, recovery, objective, seed and optimizer settings')


def scorer_state(model):
    return {name: value for name, value in model.state_dict().items() if name.startswith('scorer.')}


def parameter_count(model):
    return dict(total=sum(p.numel() for p in model.parameters()) - model.reader.seg.numel(),   # seg is an unread placeholder
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))


def reader_sha256(model):
    if getattr(model, '_reader_sha256', None) is None:
        model._reader_sha256 = state_hash(model.reader.state_dict())
    return model._reader_sha256


def verify_frozen(model, cfg, *, rehash=False):
    """The checkpoint's reader identity. Raises unless only the scorer is trainable; with `rehash`, also unless
    the reader's weights still hash to the value taken when this process loaded them."""
    if (any(p.requires_grad or p.grad is not None for p in model.reader.parameters())
            or any(not p.requires_grad for p in model.scorer.parameters()) or model.reader.training):
        raise ValueError('Frozen Qwen reader or the scorer-only gradient contract was violated')
    digest = reader_sha256(model)
    if rehash and state_hash(model.reader.state_dict()) != digest:
        raise ValueError('Frozen Qwen reader changed during training')
    mark = cfg['protocol'][KEY]
    return dict(model=mark['model'], revision=mark['revision'], reader_sha256=digest)


def load_checkpoint(model, checkpoint):
    """Scorer weights from a scorer-only checkpoint, after checking it was trained on this reader."""
    mark, saved = checkpoint['config']['protocol'][KEY], checkpoint.get(KEY)
    if (not isinstance(saved, dict) or saved['model'] != mark['model'] or saved['revision'] != mark['revision']
            or saved['reader_sha256'] != reader_sha256(model)):
        raise ValueError('Checkpoint was trained on a different Qwen reader')
    state = checkpoint['model']
    if any(not name.startswith('scorer.') for name in state):
        raise ValueError('A Qwen retrofit checkpoint holds the scorer only')
    model.scorer.load_state_dict({name.removeprefix('scorer.'): value for name, value in state.items()}, strict=True)


@contextmanager
def supervised_positions(model, labels, cfg):
    """Yields None unless the run restricts logits. Otherwise yields (order [B, n], keep [B, n]): per row the
    positions whose next token is supervised, in order, padded with unsupervised positions where keep is False;
    inside the block the model returns logits at exactly those positions."""
    if not supervised_only(cfg):
        yield None; return
    valid = labels[:, 1:] != -100
    order = valid.long().argsort(dim=1, descending=True, stable=True)[:, :int(valid.sum(1).max())]
    model.reader.norm.positions = order
    try: yield order, valid.gather(1, order)
    finally: model.reader.norm.positions = None


def supervised_cross_entropy(logits, labels, order, keep):
    """Next-token losses [B, L-1], zero off the supervised positions: what cross-entropy with ignore_index gives
    on full logits."""
    targets = labels[:, 1:].gather(1, order).masked_fill(~keep, -100)
    picked = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction='none', ignore_index=-100).view_as(targets)
    return torch.zeros(labels[:, 1:].shape, dtype=picked.dtype, device=picked.device).scatter(1, order, picked)
