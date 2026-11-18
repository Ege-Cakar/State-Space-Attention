"""Explicit pure-GDN/inter-layer hybrids on the pinned official HOLA/FLA backend.

This separate adapter changes no existing SLM recipes. Supported blocks use plain
GDN with causal shortconv, L2 Q/K, SwiGLU and pre-RMSNorm; native attention has
RoPE and no Q/K norm or sinks.
"""
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import subprocess

import torch
from torch import nn

from .config import HOLA_COMMIT


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer')


def _positive_number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


@dataclass(frozen=True)
class AttentionConfig:
    num_heads: int
    num_kv_heads: int
    qkv_bias: bool
    window_size: int | None  # Includes the current token; None means full causal attention.
    rope_theta: float

    def __post_init__(self):
        for name in ('num_heads', 'num_kv_heads'):
            _positive_int(getattr(self, name), name)
        if self.num_heads % self.num_kv_heads:
            raise ValueError('Attention heads must be divisible by KV heads')
        if type(self.qkv_bias) is not bool:
            raise ValueError('qkv_bias must be explicit boolean')
        if self.window_size is not None:
            _positive_int(self.window_size, 'window_size')
        _positive_number(self.rope_theta, 'rope_theta')


@dataclass(frozen=True)
class BackboneConfig:
    source_commit: str
    layer_types: tuple[str, ...]  # Explicit zero-based order; never infer a hybrid placement.
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    num_heads: int
    head_dim: int
    expand_v: float
    use_gate: bool
    conv_size: int
    norm_eps: float
    initializer_range: float
    tie_word_embeddings: bool
    allow_neg_eigval: bool
    attention: AttentionConfig | None

    def __post_init__(self):
        if self.source_commit != HOLA_COMMIT:
            raise ValueError('Only the audited HOLA source commit is supported')
        if (type(self.layer_types) is not tuple or not self.layer_types or
                any(t not in ('gdn', 'full', 'swa') for t in self.layer_types) or
                'gdn' not in self.layer_types):
            raise ValueError('layer_types must explicitly list GDN and optional full/SWA layers')
        for name in ('hidden_size', 'intermediate_size', 'vocab_size', 'max_position_embeddings',
                     'num_heads', 'head_dim', 'conv_size'):
            _positive_int(getattr(self, name), name)
        for name in ('expand_v', 'norm_eps', 'initializer_range'):
            _positive_number(getattr(self, name), name)
        for name in ('use_gate', 'tie_word_embeddings', 'allow_neg_eigval'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} must be explicit boolean')
        v = self.head_dim*self.expand_v
        if self.head_dim > 256 or self.head_dim % 16 or v % 16:
            raise ValueError('Supported key/value head widths are multiples of 16; keys <=256')
        types = set(self.layer_types)-{'gdn'}
        if not types:
            if self.attention is not None:
                raise ValueError('Pure GDN must set attention=None')
            return
        if len(types) != 1 or not isinstance(self.attention, AttentionConfig):
            raise ValueError('Native backend supports one explicit full or SWA attention configuration')
        if ('swa' in types) != (self.attention.window_size is not None):
            raise ValueError('SWA requires a window; full attention requires window_size=None')
        if self.hidden_size % self.attention.num_heads or (self.hidden_size//self.attention.num_heads) % 2:
            raise ValueError('Attention requires an even head dimension dividing hidden_size')

    def backend_kwargs(self):
        """Translate the scoped architecture without adopting a training recipe."""
        result = asdict(self)
        for name in ('source_commit', 'layer_types', 'attention'):
            result.pop(name)
        attn = None if self.attention is None else asdict(self.attention)
        if attn is not None:
            attn['layers'] = [i for i, t in enumerate(self.layer_types) if t != 'gdn']
        return result | dict(num_hidden_layers=len(self.layer_types), attn=attn, attn_mode='chunk',
            use_short_conv=True, num_query_groups=1, num_v_heads=None, hidden_ratio=None,
            hidden_act='swish', rel_mode='none', attnres_block_size=None, use_gdn_swa=False,
            fuse_norm=True, fuse_swiglu=True, fuse_cross_entropy=False,
            fuse_linear_cross_entropy=False, use_l2warp=False, use_cache=False)

    def parameter_count(self):
        """Unique trainable scalars in this scoped pinned graph, including embeddings."""
        d, h, k = self.hidden_size, self.num_heads, self.head_dim
        v = int(k*self.expand_v)
        common = 2*d + 3*d*self.intermediate_size
        gdn = d*(2*h*k + (2+int(self.use_gate))*h*v + 2*h)
        gdn += h*(2*k+v)*self.conv_size + 2*h + v
        attention = 0
        if self.attention is not None:
            a = self.attention
            kv = a.num_kv_heads*(d//a.num_heads)
            attention = 2*d*d + 2*d*kv + int(a.qkv_bias)*(d+2*kv)
        return (self.vocab_size*d*(1 if self.tie_word_embeddings else 2) + d +
                sum(common + (gdn if t == 'gdn' else attention) for t in self.layer_types))

    def state_payload(self, *, context, batch_size, kv_dtype, conv_dtype, recurrent_dtype):
        """Analytical persistent tensor payload; excludes weights, scratch and metadata.

        The pinned recurrent kernel writes FP32 final states. Caller supplies all
        dtypes so BF16 model weights cannot silently imply BF16 recurrent state.
        This adapter's forward recomputes prefixes and does not allocate this cache.
        """
        _positive_int(context, 'context'); _positive_int(batch_size, 'batch_size')
        if recurrent_dtype != torch.float32:
            raise ValueError('Pinned GDN final recurrent state is FP32')
        allowed = (torch.float16, torch.bfloat16, torch.float32)
        if kv_dtype not in allowed or conv_dtype not in allowed:
            raise ValueError('KV/conv payload requires fp16, bf16 or fp32')
        sizes = [torch.empty((), dtype=t).element_size() for t in (kv_dtype,conv_dtype,recurrent_dtype)]
        n = self.layer_types.count('gdn'); h, k = self.num_heads, self.head_dim
        v = int(k*self.expand_v)
        parts = dict(recurrent=n*sizes[2]*h*k*v, convolution=n*sizes[1]*h*(2*k+v)*self.conv_size)
        if self.attention is not None:
            a = self.attention
            slots = context if a.window_size is None else min(context, a.window_size)
            parts['kv'] = (len(self.layer_types)-n)*sizes[0]*2*a.num_kv_heads*(self.hidden_size//a.num_heads)*slots
        parts = {key: batch_size*value for key, value in parts.items()}
        return dict(bytes=sum(parts.values()), components=parts, measured=False,
                    method='Persistent tensor payload only; excludes weights, scratch and metadata')


class ThesisBackboneLM(nn.Module):
    """Native pinned graph; no CPU substitute, training policy, or streaming claim."""
    def __init__(self, config: BackboneConfig):
        super().__init__()
        if not isinstance(config, BackboneConfig):
            raise TypeError('An explicit BackboneConfig is required')
        try:
            import fla
            from fla.models.gated_deltanet.configuration_gated_deltanet import GatedDeltaNetConfig
            from fla.models.gated_deltanet.modeling_gated_deltanet import GatedDeltaNetForCausalLM
        except ImportError as exc:
            raise RuntimeError('Install the pinned HOLA backend and FlashAttention for hybrids') from exc
        root = Path(fla.__file__).resolve().parent.parent
        def git(*args):
            return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
        try:
            valid = git('rev-parse', 'HEAD') == config.source_commit
            clean = not git('status', '--porcelain', '--', 'fla')
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError('Cannot verify pinned backend checkout') from exc
        if not valid or not clean:
            raise RuntimeError('Backend must match the unchanged pinned FLA source')
        self.reader = GatedDeltaNetForCausalLM(GatedDeltaNetConfig(**config.backend_kwargs()))
        if sum(p.numel() for p in self.parameters()) != config.parameter_count():
            raise RuntimeError('Official graph differs from audited parameter count')

    def forward(self, input_ids, attention_mask=None, phase=None, grad_checkpoint=False):
        if phase:
            raise ValueError('GDN/attention has no SSA phase options')
        if attention_mask is not None and (attention_mask.ndim != 2 or
                attention_mask.shape != input_ids.shape or not bool((attention_mask == 1).all())):
            raise ValueError('Initial thesis adapter supports equal-length unpadded batches only')
        if grad_checkpoint != self.reader.is_gradient_checkpointing:
            if grad_checkpoint:
                self.reader.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            else:
                self.reader.gradient_checkpointing_disable()
        return self.reader(input_ids=input_ids, attention_mask=None, use_cache=False,
                           return_dict=True).logits
