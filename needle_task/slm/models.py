"""Explicit model adapters and analytical parameter/state accounting.

State estimates describe a minimal deployment cache, not this prefix-recomputing
evaluation adapter's allocation. Weights, activations and kernel scratch are excluded.
"""
import copy
from dataclasses import fields
from pathlib import Path
import subprocess

import torch
from torch import nn

from .config import HOLA_COMMIT
from ..ssa import SSAConfig
from ..ssa_semi import build_semi_model
from ..learned_eviction import ARCHITECTURES as LEARNED_EVICTION, LearnedEvictionLM, validate as validate_eviction
from ..transformer import TransformerConfig, TransformerLM


def exact_fields(value, names, label):
    names = set(names)
    if not isinstance(value,dict):
        raise ValueError(f'{label} requires explicit fields')
    if set(value) != names:
        raise ValueError(f'{label} fields: missing={names-set(value)}, unknown={set(value)-names}')
    if any(v is None for v in value.values()):
        raise ValueError(f'{label} contains unresolved settings')


def official_config(architecture):
    if architecture not in ('hola', 'gdn_state_matched'):
        raise ValueError('Unknown official architecture')
    return dict(architecture=architecture, source_commit=HOLA_COMMIT, reader=dict(
        hidden_size=1024, num_hidden_layers=24, num_heads=4, head_dim=256,
        expand_v=1. if architecture == 'hola' else 2.25, intermediate_size=2816,
        vocab_size=32000, max_position_embeddings=2048, conv_size=4, norm_eps=1e-6,
        initializer_range=.02, gdn_swa_window=64, gdn_swa_chunk=256,
        gdn_swa_gate_init=-4., gdn_swa_tau_init=1.))


def _reader_config(cfg):
    # Old SSA checkpoints predate optional K/V rounding; preserve their stored identity.
    return {'kv_dtype':'float32', **cfg['reader']} if cfg['architecture']=='ssa' else cfg['reader']


def validate_model(cfg):
    if not isinstance(cfg,dict) or 'architecture' not in cfg or not isinstance(cfg.get('reader'),dict):
        raise ValueError('Model architecture and reader settings must be explicit')
    arch = cfg['architecture']; r = _reader_config(cfg)
    if arch == 'transformer' or arch in LEARNED_EVICTION:
        r = {'attention_window': 0, **r}
    if arch in LEARNED_EVICTION:          # DCP/DMS baselines: the Transformer reader plus eviction gates
        exact_fields(cfg, ('architecture', 'reader', 'eviction'), 'model')
        exact_fields(r, (f.name for f in fields(TransformerConfig)), 'reader')
        validate_eviction(LEARNED_EVICTION[arch], cfg['eviction'], r)
        return
    if arch in ('hola', 'gdn_state_matched'):
        ref = official_config(arch)
        exact_fields(cfg, ref, 'model'); exact_fields(r, ref['reader'], 'reader')
        if cfg['source_commit'] != HOLA_COMMIT:
            raise ValueError('Official backend must use the audited HOLA commit')
        if r['head_dim'] > 256 or r['head_dim'] * r['expand_v'] % 1:
            raise ValueError('Unsupported GDN key/value head dimensions')
        return
    cls = {'ssa': SSAConfig, 'transformer': TransformerConfig}.get(arch)
    if cls is None:
        raise ValueError(f'Unknown architecture: {arch}')
    exact_fields(cfg, ('architecture', 'reader', 'scorer') if arch == 'ssa' else
                 ('architecture', 'reader'), 'model')
    exact_fields(r, (f.name for f in fields(cls)), 'reader')
    if r['d_model'] % r['n_heads'] or r['d_ff'] <= 0:
        raise ValueError('Invalid reader dimensions')
    if arch == 'ssa':
        # 'mode' (score mode) is optional; absent means the original re-scoring policy.
        exact_fields(cfg['scorer'], ('dim', 'layers', 'age_gain', 'pos_feats')
                     + (('mode',) if 'mode' in cfg['scorer'] else ()), 'scorer')
        if r['evict_mode'] != 'learned' or r['evict_delay'] or r['score_ema']:
            raise ValueError('This run family uses the plain learned semi-parallel SSA policy')
        if r['position_mode'] != 'original':
            raise ValueError('Bias-preserving annealing requires original positions')
        if type(r['seg_bias']) is not bool or r['mem_chunks'] < 1 or cfg['scorer']['dim'] % 4:
            raise ValueError('SSA requires an explicit slot-bias flag, memory, and scorer dim divisible by 4')


class LocalLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.architecture = cfg['architecture']
        if self.architecture == 'ssa':
            s = cfg['scorer']
            self.reader, self.scorer = build_semi_model(**_reader_config(cfg), scorer_dim=s['dim'],
                scorer_layers=s['layers'], scorer_age_gain=s['age_gain'], scorer_pos_feats=s['pos_feats'],
                scorer_mode=s.get('mode', 'rescore'))
        elif self.architecture in LEARNED_EVICTION:
            self.reader = LearnedEvictionLM(TransformerConfig(**cfg['reader']), LEARNED_EVICTION[self.architecture],
                                            cfg['eviction'])
        else:
            self.reader = TransformerLM(TransformerConfig(**cfg['reader']))

    def forward(self, input_ids, attention_mask=None, phase=None, grad_checkpoint=False, return_aux=False):
        # Right padding cannot affect any earlier supervised token in these causal readers.
        if attention_mask is not None and (attention_mask[:, 1:] & ~attention_mask[:, :-1]).any():
            raise ValueError('Local readers require right padding')
        if self.architecture == 'transformer':
            return self.reader(input_ids, grad_checkpoint=grad_checkpoint)
        if self.architecture in LEARNED_EVICTION:
            return self.reader(input_ids, grad_checkpoint=grad_checkpoint, valid=attention_mask)
        from experiments.token_train import token_step
        options = {} if phase is None else phase
        result = token_step(self.reader, self.scorer, input_ids, grad_checkpoint=grad_checkpoint,
                            preserve_soft_bias=True, return_scores=return_aux, **options)
        return result if return_aux else result[0]


class OfficialLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        try:
            import fla
            from fla.models.gated_deltanet.configuration_gated_deltanet import GatedDeltaNetConfig
            from fla.models.gated_deltanet.modeling_gated_deltanet import GatedDeltaNetForCausalLM
        except ImportError as e:
            raise RuntimeError('Install the pinned official HOLA backend; see REPRODUCE.md') from e
        root = Path(fla.__file__).resolve().parent.parent
        def git(*args):
            return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
        if git('rev-parse', 'HEAD') != HOLA_COMMIT or git('status', '--porcelain', '--untracked-files=no', '--', 'fla'):
            raise RuntimeError('HOLA backend must be an unchanged checkout of the pinned commit')
        r = dict(cfg['reader'])
        r.update(attn_mode='chunk', num_query_groups=1, use_gate=True, use_short_conv=True,
            allow_neg_eigval=False, hidden_act='swish', tie_word_embeddings=True,
            fuse_norm=True, fuse_swiglu=True, fuse_cross_entropy=False,
            fuse_linear_cross_entropy=False, use_l2warp=False, use_cache=False,
            rel_mode='none', use_gdn_swa=cfg['architecture']=='hola', gdn_swa_evict='betae',
            gdn_swa_cache_norm='rms', gdn_swa_tau_freeze=True, gdn_swa_cache_kernel='sdpa')
        self.reader = GatedDeltaNetForCausalLM(GatedDeltaNetConfig(**r))
        actual = sum(p.numel() for p in self.parameters())
        if actual != parameter_count(cfg)['total']:
            raise RuntimeError(f'Official graph/count mismatch: {actual}')

    def forward(self, input_ids, attention_mask=None, phase=None, grad_checkpoint=False):
        if grad_checkpoint != self.reader.is_gradient_checkpointing:
            if grad_checkpoint:
                self.reader.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            else:
                self.reader.gradient_checkpointing_disable()
        return self.reader(input_ids=input_ids, attention_mask=attention_mask,
                           use_cache=False, return_dict=True).logits


def make_model(cfg):
    validate_model(cfg)
    return LocalLM(cfg) if cfg['architecture'] in ('ssa', 'transformer', *LEARNED_EVICTION) else OfficialLM(cfg)


def parameter_count(cfg):
    validate_model(cfg)
    r = cfg['reader']; arch = cfg['architecture']
    if arch in ('ssa', 'transformer', *LEARNED_EVICTION):
        with torch.device('meta'):
            model = make_model(cfg)
        return dict(total=sum(p.numel() for p in model.parameters()),
                    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    d, h, k = r['hidden_size'], r['num_heads'], r['head_dim']
    v = int(k*r['expand_v']); K, V = h*k, h*v
    layer = d*(2*K + 3*V + 2*h) + (2*K + V)*r['conv_size'] + 2*h + v
    layer += 2*d + 3*d*r['intermediate_size']
    frozen = 0
    if arch == 'hola':
        layer += 2*k + 3*h
        frozen = h*r['num_hidden_layers']
    total = r['vocab_size']*d + d + layer*r['num_hidden_layers']
    return dict(total=total, trainable=total-frozen)


def solve_ff(cfg, target, multiple):
    """Closest total count at the requested FF alignment; no hidden architecture search."""
    if target <= 0 or multiple < 1:
        raise ValueError('Target and FF alignment must be positive')
    out = copy.deepcopy(cfg); r = out['reader']
    key = 'd_ff' if 'd_ff' in r else 'intermediate_size'
    r[key] = multiple; a = parameter_count(out)['total']
    r[key] = 2*multiple; delta = parameter_count(out)['total']-a
    r[key] = multiple*max(1, round(1+(target-a)/delta))
    return out


def state_budget(cfg, *, context):
    validate_model(cfg)
    r = cfg['reader']; arch = cfg['architecture']
    if arch == 'transformer':
        keys = min(context, r.get('attention_window', 0) or context)
        parts = dict(kv=4*r['n_layers']*r['d_model']*keys)
    elif arch == 'ssa':
        chunks = r['mem_chunks']+r['window_chunks']+1
        tokens = chunks*r['chunk_size']
        parts = dict(kv=4*r['n_layers']*r['d_model']*tokens,
                     token_ids=8*tokens, chunk_positions=8*chunks, cursor=8)
    else:
        n,h,k = r['num_hidden_layers'],r['num_heads'],r['head_dim']
        v = int(k*r['expand_v'])
        parts = dict(recurrent=4*n*h*k*v, convolution=2*n*h*(2*k+v)*r['conv_size'])
        if arch == 'hola':
            slots = r['gdn_swa_window']+r['gdn_swa_chunk']
            parts.update(kv=2*n*h*(k+v)*slots, scores=4*n*h*slots, counters=16*n)
    return dict(bytes=sum(parts.values()), components=parts, batch_size=1,
                kv_dtype='bfloat16', recurrent_dtype='float32', measured=False,
                method='Minimal deployment payload; SSA re-embeds retained int64 token IDs')
