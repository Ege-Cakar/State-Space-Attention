"""Canonical pinned HOLA surprise cache with explicit scaled geometry.

No production SLM configuration is changed. Returned-state inventories exclude
weights/optimizer/archive and describe real tensors, not an allocation estimate.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import inspect
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn

from .config import HOLA_COMMIT
from .thesis_backbones import BackboneConfig
from .thesis_memory import tensor_memory
from .thesis_memory_probe import _NATIVE_CACHE_SHA256
from .thesis_native_precision import install_native_precision


@dataclass(frozen=True)
class HOLAConfig:
    backbone: BackboneConfig
    window_size: int
    block_size: int
    pad_token_id: int | None
    bos_token_id: int | None
    eos_token_id: int | None

    def __post_init__(self):
        b = self.backbone
        if not isinstance(b, BackboneConfig):
            raise TypeError('An explicit BackboneConfig is required')
        if (set(b.layer_types) != {'gdn'} or b.attention is not None or
                b.num_heads*b.head_dim != b.hidden_size or b.expand_v != 1 or
                not b.use_gate or not b.tie_word_embeddings or b.allow_neg_eigval or
                b.conv_size != 4 or b.norm_eps != 1e-6 or b.initializer_range != .02):
            raise ValueError('Preserve canonical HOLA topology, expansion, convolution, norm and initialization')
        for n in ('window_size', 'block_size'):
            if type(getattr(self, n)) is not int or getattr(self, n) < 1:
                raise ValueError(f'{n} must be an explicit positive integer')
        for n in ('pad_token_id', 'bos_token_id', 'eos_token_id'):
            x = getattr(self, n)
            if x is not None and (type(x) is not int or not 0 <= x < b.vocab_size):
                raise ValueError(f'{n} must be an explicit token ID or None')

    def backend_kwargs(self):
        return self.backbone.backend_kwargs() | dict(use_gdn_swa=True,
            gdn_swa_evict='betae', gdn_swa_cache_norm='rms', gdn_swa_cache_kernel='sdpa',
            gdn_swa_window=self.window_size, gdn_swa_chunk=self.block_size,
            gdn_swa_gate_init=-4., gdn_swa_tau_init=1., gdn_swa_tau_freeze=True,
            pad_token_id=self.pad_token_id, bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id)


def validate_hola_call(input_ids, *, training, use_cache, has_past, attention_mask):
    if input_ids.ndim != 2 or not input_ids.shape[0] or not input_ids.shape[1]:
        raise ValueError('A nonempty [batch, tokens] input is required')
    if training and (use_cache or has_past):
        raise ValueError('Canonical returned cache is inference-only, not training state')
    if has_past and (not use_cache or input_ids.shape[1] != 1):
        raise ValueError('Existing HOLA cache continuation requires exactly one token and use_cache=True')
    if attention_mask is not None and (attention_mask.shape != input_ids.shape or
            attention_mask.is_floating_point() or not bool(attention_mask.all())):
        raise ValueError('Scoped HOLA adapter requires equal-length unpadded batches and integer/bool masks')


def load_model_classes(source_root):
    """Verify the pinned checkout and import its config/model classes.

    Call this outside any ``torch.device('meta')`` context. The first FLA import
    pulls in ``torch._dynamo``, whose import-time tensor ops re-enter the still
    half-initialized module while a device mode is active (torch 2.7.0 circular
    import: every HOLA/laLTE meta-first probe).
    """
    root = Path(source_root).resolve()
    try:
        git = lambda *args: subprocess.check_output(['git', '-C', str(root), *args], text=True,
                                                    stderr=subprocess.DEVNULL).strip()
        if git('rev-parse', 'HEAD') != HOLA_COMMIT or git('status', '--porcelain', '--untracked-files=all', '--', 'fla'):
            raise RuntimeError('HOLA requires the unchanged pinned checkout')
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError('Cannot verify pinned HOLA checkout') from e
    for name, module in tuple(sys.modules.items()):
        if name == 'fla' or name.startswith('fla.'):
            path = getattr(module, '__file__', None)
            if path is None or not Path(path).resolve().is_relative_to(root/'fla'):
                raise RuntimeError('Another FLA backend is imported; use a separate process')
    sys.path.insert(0, str(root))
    try:
        from fla.models.gated_deltanet.configuration_gated_deltanet import GatedDeltaNetConfig
        from fla.models.gated_deltanet.modeling_gated_deltanet import GatedDeltaNetForCausalLM
    except ImportError as e:
        raise RuntimeError('A provisioned native HOLA runtime is required; no CPU substitute') from e
    return root, GatedDeltaNetConfig, GatedDeltaNetForCausalLM


class CanonicalHOLA(nn.Module):
    """Original native graph, with selected FP32-parameter/BF16-kernel policy."""
    def __init__(self, config, *, source_root):
        super().__init__()
        if not isinstance(config, HOLAConfig):
            raise TypeError('Explicit HOLAConfig required')
        if torch.get_default_dtype() != torch.float32:
            raise ValueError('Construct the canonical model with FP32 default dtype')
        root, Config, Model = load_model_classes(source_root)
        self.config = config
        self.reader = Model(Config(**config.backend_kwargs()))
        policy = install_native_precision(self.reader, source_root=root, backend='hola')
        self.manifest = dict(method='canonical_hola_explicit_scaled_geometry', source_commit=HOLA_COMMIT,
                             config=asdict(config), precision=policy.manifest,
                             parameters=self.parameter_counts(), uncached_short_prefix_policy=dict(
                                 version=1, method='right_pad_to_native_topk_then_slice_real_logits',
                                 minimum_tokens=self.native_prefill_min_tokens))

    @property
    def native_prefill_min_tokens(self):
        return self.config.block_size*((self.config.window_size-1)//self.config.block_size)+1

    def uncached_logits(self, input_ids, *, grad_checkpoint=False, logits_to_keep=0):
        """Source-compatible short prefixes; no padded cache is ever produced."""
        validate_hola_call(input_ids, training=self.training, use_cache=False,
                           has_past=False, attention_mask=None)
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError('logits_to_keep must be a nonnegative integer')
        length = input_ids.size(1)
        extra = max(0, self.native_prefill_min_tokens-length)
        if extra:
            if self.config.pad_token_id is None:
                raise ValueError('Short-prefix compatibility requires an explicit pad_token_id')
            input_ids = torch.cat((input_ids,input_ids.new_full(
                (input_ids.size(0),extra),self.config.pad_token_id)),1)
        logits = self(input_ids,use_cache=False,grad_checkpoint=grad_checkpoint,
                      logits_to_keep=0 if extra else logits_to_keep).logits
        return logits[:,:length][:,-logits_to_keep:].clone() if extra else logits

    def parameter_counts(self):
        p = tuple(self.parameters())
        return dict(total=sum(x.numel() for x in p), trainable=sum(x.numel() for x in p if x.requires_grad),
                    frozen=sum(x.numel() for x in p if not x.requires_grad),
                    method='unique parameters of instantiated original native modules')

    def forward(self, input_ids, *, use_cache, past_key_values=None, attention_mask=None,
                labels=None, grad_checkpoint=False, logits_to_keep=0):
        validate_hola_call(input_ids, training=self.training, use_cache=use_cache,
                           has_past=past_key_values is not None, attention_mask=attention_mask)
        if labels is not None and use_cache:
            raise ValueError('Labels require use_cache=False')
        if grad_checkpoint != self.reader.is_gradient_checkpointing:
            if grad_checkpoint:
                self.reader.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            else:
                self.reader.gradient_checkpointing_disable()
        return self.reader(input_ids=input_ids, attention_mask=None, use_cache=use_cache,
                           past_key_values=past_key_values, labels=labels, return_dict=True,
                           logits_to_keep=logits_to_keep)


def count_hola_graph(config, *, source_root):
    """Instantiate actual native modules on meta; no allocation/forward claim."""
    load_model_classes(source_root)  # First import must happen outside the meta device mode.
    with torch.device('meta'):
        model = CanonicalHOLA(config, source_root=source_root)
    return model.parameter_counts() | dict(allocation_measured=False, instantiated_device='meta')


def hola_ff_candidates(config, *, source_root, target_parameters, alignment):
    """Return neighboring FF candidates from actual graphs; choose neither silently."""
    if type(target_parameters) is not int or target_parameters < 1 or type(alignment) is not int or alignment < 1:
        raise ValueError('Positive explicit target_parameters and FF alignment are required')
    def at(ff):
        return replace(config, backbone=replace(config.backbone, intermediate_size=ff))
    low = count_hola_graph(at(alignment), source_root=source_root)['total']
    high = count_hola_graph(at(2*alignment), source_root=source_root)['total']
    step = high-low
    if step <= 0:
        raise RuntimeError('Native FF parameter count is not increasing')
    k = max(1, 1+(target_parameters-low)//step)
    result = []
    for multiple in (k, k+1):
        candidate = at(multiple*alignment)
        actual = count_hola_graph(candidate, source_root=source_root)
        result.append(dict(config=asdict(candidate), parameters=actual,
                           delta=actual['total']-target_parameters))
    return result


def hola_state_tensors(states, *, config, batch_size, context):
    """Exact returned schema, including full committed/buffer storage and cursors.

    Exported dictionaries are allowed for CPU schema tests. Only
    hola_cache_tensors verifies the provenance of a live native cache object.
    """
    if not isinstance(config, HOLAConfig) or type(batch_size) is not int or batch_size < 1 or type(context) is not int or context < 1:
        raise ValueError('Explicit config, positive batch_size and consumed context required')
    b = config.backbone
    if not isinstance(states, (list, tuple)) or len(states) != len(b.layer_types):
        raise ValueError('Require a populated cache for every HOLA layer')
    h, k, v, w, c = b.num_heads, b.head_dim, int(b.head_dim*b.expand_v), config.window_size, config.block_size
    names = ('recurrent_state', 'committed_key', 'committed_value', 'committed_score',
             'buffer_key', 'buffer_value', 'buffer_score', 'buffer_length', 'position')
    shapes = ((batch_size,h,v,k), (batch_size,h,w,k), (batch_size,h,w,v), (batch_size,h,w),
              (batch_size,h,c,k), (batch_size,h,c,v), (batch_size,h,c), (), ())
    dtypes = (torch.float32, torch.bfloat16, torch.bfloat16, torch.float32,
              torch.bfloat16, torch.bfloat16, torch.float32, torch.int64, torch.int64)
    named = {}
    for i, state in enumerate(states):
        if not isinstance(state, dict) or set(state) != {'recurrent_state','attn_state','conv_state','ffn_state'}:
            raise ValueError('Unknown/missing HOLA state fields')
        recurrent, conv = state['recurrent_state'], state['conv_state']
        if not isinstance(recurrent, (tuple,list)) or len(recurrent) != 9:
            raise ValueError('Canonical HOLA requires exactly nine recurrent/cache tensors')
        if state['attn_state'] is not None or state['ffn_state'] is not None or not isinstance(conv, (tuple,list)) or len(conv) != 3:
            raise ValueError('Canonical HOLA requires three conv states and no separate attention/FFN state')
        rows = list(zip(names, recurrent, shapes, dtypes))
        rows += [(f'conv.{n}', t, (batch_size,width,b.conv_size), torch.bfloat16)
                 for n,t,width in zip(('q','k','v'),conv,(h*k,h*k,h*v))]
        for name, tensor, shape, dtype in rows:
            if not isinstance(tensor,torch.Tensor) or tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(f'layers.{i}.{name}: missing tensor or wrong shape/dtype')
            named[f'layers.{i}.{name}'] = tensor
        if int(recurrent[-2].item()) != context % c or int(recurrent[-1].item()) != context:
            raise ValueError('HOLA device cursor disagrees with consumed context')
    if len({t.device for t in named.values()}) != 1:
        raise ValueError('HOLA request tensors must occupy one device')
    tensor_memory(named)
    return named


def hola_cache_tensors(cache, *, config, batch_size, context):
    cls = type(cache)
    if cls.__module__ != 'fla.models.utils' or cls.__name__ not in ('Cache','FLACache','LegacyFLACache'):
        raise TypeError('Expected an actual pinned native cache object')
    if hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest() != _NATIVE_CACHE_SHA256:
        raise ValueError('Native cache source does not match the pinned HOLA schema')
    if any(cache.get_seq_length(i) != context for i in range(len(config.backbone.layer_types))):
        raise ValueError('Native layer cursors disagree with consumed context')
    return hola_state_tensors(tuple(cache), config=config, batch_size=batch_size, context=context)
