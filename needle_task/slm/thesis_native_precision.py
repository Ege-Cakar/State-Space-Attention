"""FP32 native models with scoped BF16 Q/K/V kernel inputs.

The pinned algorithms, modules, parameters, state_dict keys and initialization
are unchanged. CUDA validation is required; CPU tests exercise boundaries only.
Checkpoint ``policy.manifest`` externally and reinstall before loading a run.
"""
from functools import wraps
import inspect
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn

from .config import HOLA_COMMIT
from .thesis_lalte import source_identity, verify_source


def _fp32_parameters(model):
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Native precision policy requires all parameters to remain FP32')


def _canonical_hola_cache(mixer):
    return (getattr(mixer, 'use_gdn_swa', False) and
            mixer.gdn_swa_evict == 'betae' and mixer.gdn_swa_cache_norm == 'rms' and
            mixer.gdn_swa_cache_kernel == 'sdpa' and not mixer.swa_tau.requires_grad)


def validate_optimizer_precision(optimizer):
    """Check actual initialized optimizer tensors, including resumed moments."""
    if any(p.dtype != torch.float32 for g in optimizer.param_groups for p in g['params']):
        raise ValueError('Optimizer parameters must remain FP32')
    for state in optimizer.state.values():
        if any(isinstance(t, (dict, list, tuple)) for t in state.values()):
            raise ValueError('Unsupported nested optimizer state; cannot verify precision')
        if any(isinstance(t, torch.Tensor) and t.is_floating_point() and t.dtype != torch.float32
               for t in state.values()):
            raise ValueError('Floating optimizer state must remain FP32')


class NativePrecisionPolicy:
    def __init__(self, reader, manifest):
        self.reader, self.manifest, self._changes = reader, manifest, []

    def __deepcopy__(self, memo):
        raise TypeError('Reconstruct and reinstall native precision, then load a copied state_dict')

    def remove(self):
        """Remove only these wrappers; do not alter weights, caches or config."""
        if any(module.forward is not wrapped for module, wrapped in self._changes):
            raise RuntimeError('A native precision forward wrapper was replaced externally')
        for module, _ in reversed(self._changes):
            del module.forward
        self._changes.clear()
        if getattr(self.reader, '_ssa_native_precision', None) is self:
            del self.reader._ssa_native_precision


def _install_boundaries(reader, *, projections, outputs, routers, device_type, manifest):
    """Internal boundary primitive; CPU is used only in isolated dispatch tests."""
    if hasattr(reader, '_ssa_native_precision'):
        raise ValueError('Native precision policy is already installed')
    modules = [reader, *(m for _, m in projections + outputs + routers)]
    if len({id(m) for m in modules}) != len(modules) or any('forward' in m.__dict__ for m in modules):
        raise ValueError('Conflicting or preexisting forward wrapper')
    _fp32_parameters(reader)
    policy = NativePrecisionPolicy(reader, manifest)

    def patch(module, mode):
        original = module.forward

        @wraps(original)
        def forward(*args, **kwargs):
            if mode == 'reader':
                _fp32_parameters(reader)
                if any(p.device.type != device_type for p in reader.parameters()):
                    raise ValueError(f'Native execution requires {device_type} parameters')
                # Both pinned HF signatures put mask/embeddings at positions 1/2.
                mask = kwargs.get('attention_mask', args[1] if len(args) > 1 else None)
                if mask is not None and (mask.is_floating_point() or mask.is_complex()):
                    raise ValueError('attention_mask must be boolean/integer to avoid FP32 Q/K promotion')
                embeds = kwargs.get('inputs_embeds', args[2] if len(args) > 2 else None)
                if embeds is not None and embeds.dtype != torch.float32:
                    raise ValueError('Native input embeddings must remain FP32')
            with torch.autocast(device_type, dtype=torch.bfloat16, enabled=mode == 'projection'):
                if mode == 'output':
                    if args:
                        args = (args[0].float(), *args[1:])
                    else:
                        kwargs = dict(kwargs, input=kwargs['input'].float())
                elif mode == 'router':
                    args = tuple(x.float() if isinstance(x, torch.Tensor) and i < 2 else x
                                 for i, x in enumerate(args))
                    kwargs = {k: v.float() if k in ('k', 'v') else v for k, v in kwargs.items()}
                result = original(*args, **kwargs)
            if mode == 'projection' and result.dtype != torch.bfloat16:
                raise RuntimeError('Native Q/K/V projection did not produce BF16; refusing FP16 fallback')
            if mode == 'reader':
                values = [result] if isinstance(result, torch.Tensor) else [
                    getattr(result, k, None) for k in ('logits', 'last_hidden_state', 'loss')]
                if any(isinstance(x, torch.Tensor) and x.dtype != torch.float32 for x in values):
                    raise RuntimeError('Native residual/logit/loss boundary did not remain FP32')
            if mode == 'router':
                score, selected, k, v = result
                if score.dtype != torch.float32:
                    raise RuntimeError('laLTE router score must remain FP32')
                result = score, selected, k.to(torch.bfloat16), v.to(torch.bfloat16)
            return result

        module.forward = forward
        policy._changes.append((module, forward))

    patch(reader, 'reader')
    for _, module in projections:
        patch(module, 'projection')
    for _, module in outputs:
        patch(module, 'output')
    for _, module in routers:
        patch(module, 'router')
    reader._ssa_native_precision = policy
    return policy


def install_native_precision(reader, *, source_root, backend):
    """Install the selected policy on an already constructed native HF reader.

    Supported: pinned GDN/full/SWA, canonical HOLA, current SSA mixers, and laLTE.
    All parameters must already be FP32. Move them to CUDA before execution.
    Each backend requires its own process; this function does not import FLA.
    """
    if backend not in ('hola', 'lalte'):
        raise ValueError('backend must be hola or lalte')
    root = Path(source_root).resolve()
    expected = ('fla.models.gated_deltanet.modeling_gated_deltanet', 'GatedDeltaNetForCausalLM') if backend == 'hola' else (
        'fla.models.hybrid_gated_deltanet.modeling_hybrid_gated_deltanet', 'HybridGatedDeltaNetForCausalLM')
    if (type(reader).__module__, type(reader).__name__) != expected:
        raise ValueError('Expected the supported native HF reader, not a wrapper or substitute')
    if backend == 'lalte':
        commit = source_identity(verify_source(root))[0]
    else:
        commit = HOLA_COMMIT
        try:
            git = lambda *args: subprocess.check_output(['git', '-C', str(root), *args], text=True,
                                                        stderr=subprocess.DEVNULL).strip()
            if git('rev-parse', 'HEAD') != commit or git('status', '--porcelain', '--untracked-files=all', '--', 'fla'):
                raise ValueError('Native checkout must match the unchanged pinned source')
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError('Cannot verify pinned native checkout') from error
    for name, module in tuple(sys.modules.items()):
        if name == 'fla' or name.startswith('fla.'):
            file = getattr(module, '__file__', None)
            if file is None or not Path(file).resolve().is_relative_to(root/'fla'):
                raise ValueError('A different FLA backend is already imported; use separate processes')
    for module in reader.modules():
        if 'forward' in module.__dict__:
            raise ValueError('Conflicting preexisting forward wrapper in native reader')
        if type(module).__module__.startswith('fla.') and not Path(inspect.getfile(type(module))).resolve().is_relative_to(root/'fla'):
            raise ValueError('Imported native class originates from a different backend checkout')
    if getattr(reader.config, 'attnres_block_size', None) is not None:
        raise ValueError('Attention-residual architectures are outside this precision policy')
    projections, outputs, routers, mixers = [], [], [], []
    from .thesis_ssa import NativeSSAMixer
    from .thesis_grouped_ssa import GroupedNativeSSAMixer
    for i, block in enumerate(reader.model.layers):
        mixer = block.attn; path = f'model.layers.{i}.attn'
        if type(mixer) in (NativeSSAMixer, GroupedNativeSSAMixer) and backend == 'hola':
            mixers.append(dict(path=path, kind='ssa', compute='float32'))
            continue
        kind = (type(mixer).__module__, type(mixer).__name__)
        allowed = {('fla.layers.gated_deltanet', 'GatedDeltaNet'), ('fla.layers.attn', 'Attention')}
        if backend == 'lalte':
            allowed.add(('fla.layers.lte', 'LTEAttention'))
        if kind not in allowed:
            raise ValueError(f'Unsupported native mixer at {path}: {kind}')
        if kind[1] == 'GatedDeltaNet':
            flags = ('use_lrhe', 'use_head_lift', 'use_head_diag', 'use_value_lr', 'use_low_rank_query')
            if (any(getattr(mixer, f, False) for f in flags) or
                    getattr(mixer, 'rel_mode', 'none') != 'none' or getattr(mixer, 'num_query_groups', 1) != 1):
                raise ValueError('Only the audited plain GDN mixer is supported')
            if getattr(mixer, 'use_gdn_swa', False) and not (backend == 'hola' and _canonical_hola_cache(mixer)):
                raise ValueError('Only canonical betae/RMS/SDPA/frozen-temperature HOLA cache is supported')
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            module = getattr(mixer, name)
            if type(module) is not nn.Linear:
                raise ValueError(f'Unsupported native projection: {path}.{name}')
            (outputs if name == 'o_proj' else projections).append((f'{path}.{name}', module))
        if kind[1] == 'LTEAttention':
            routers.append((f'{path}.router', mixer.router))
        mixers.append(dict(path=path, kind='HOLA' if _canonical_hola_cache(mixer) else kind[1],
                           compute='bf16_qkv_fp32_gates_router_output'))
    if not projections:
        raise ValueError('No supported native CUDA mixers were found')
    manifest = dict(policy='fp32_native_bf16', version=1, backend=backend, source_commit=commit,
        parameter_dtype='float32', optimizer_state_dtype='float32', residual_dtype='float32',
        loss_dtype='float32', qkv_compute_dtype='bfloat16', mixers=mixers,
        bf16_projection_paths=[p for p, _ in projections],
        fp32_router_paths=[p for p, _ in routers],
        precision_scope='Only Q/K/V projections autocast; native kernels consume BF16. Other model work is FP32.',
        cache_dtype_contract='Measure actual cache: BF16 convolution/KV, FP32 recurrent state; laLTE score/metadata separate')
    return _install_boundaries(reader, projections=projections, outputs=outputs, routers=routers,
                               device_type='cuda', manifest=manifest)
