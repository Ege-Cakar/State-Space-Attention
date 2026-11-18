"""Pinned upstream laLTE model and original training lifecycle, without a fallback.

Requires the MIT-licensed Idiap source (third_party/lalte, or an upstream checkout) and its CUDA runtime.
"""
import copy
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import logging
from pathlib import Path
import sys
from dataclasses import asdict, dataclass
import math
from types import SimpleNamespace

from torch import Tensor, nn

LALTE_COMMIT = 'b786cbc625c0427a5becaa4ff11d9f73ecbf42eb'
# Recorded sources by content of fla/, configs/ and lte_utils.py -> (commit, manifest adaptation label):
# upstream, and upstream plus the short-sequence training patch (third_party/lalte, the 2026-09-22 reruns).
LALTE_SOURCES = {
    'fd1bc8c19982dd150d5c9b865eac3bf63bae163c5585e72b7dca9e67d7c2fa91': (LALTE_COMMIT, 'explicit_scaled_lalte'),
    '6bf0b03ebeb151b7c161fd5ae556918e4a4997cc24fc817e7cd6ae939e50c039': ('2bc36cd651e21e23bf2ae23f0c8117cfda63226d', 'explicit_scaled_lalte_short_train_patch'),
}


def source_identity(root):
    """(commit, adaptation label) of the recorded source whose code this directory holds exactly."""
    files = [p for d in ('fla', 'configs') for p in (root / d).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts] + [root / 'lte_utils.py']
    digest = hashlib.sha256()
    for name, path in sorted((p.relative_to(root).as_posix(), p) for p in files):
        digest.update(name.encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())
    return LALTE_SOURCES.get(digest.hexdigest())


def verify_source(source_root):
    root = Path(source_root).resolve()
    try:
        if source_identity(root) is None:
            raise RuntimeError('laLTE checkout has changed source, configuration, or training helpers')
        if not (root / 'LICENSES/MIT.txt').is_file():
            raise RuntimeError('laLTE checkout is missing its license')
    except OSError as error:
        raise RuntimeError('A readable pinned laLTE checkout is required') from error
    return root


def published_config(source_root, *, scale):
    """Read an unchanged published JSON; omitted values retain pinned FLA defaults."""
    if scale not in ('0.4B', '1.4B'):
        raise ValueError('Choose a published scale explicitly: 0.4B or 1.4B')
    root = verify_source(source_root)
    return json.loads((root / f'configs/gated_delta_net_lte_{scale}.json').read_text())


@dataclass(frozen=True)
class LaLTEScaling:
    """Explicit experimental geometry; this is not a published small preset."""
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_heads: int
    head_dim: int
    expand_v: float
    attention_heads: int
    attention_kv_heads: int
    vocab_size: int
    pad_token_id: int | None
    bos_token_id: int | None
    eos_token_id: int | None
    max_position_embeddings: int
    window_size: int
    buffer_size: int
    sink_size: int
    tie_word_embeddings: bool

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name.endswith('_token_id'):
                if value is not None and (type(value) is not int or not 0 <= value < self.vocab_size):
                    raise ValueError(f'{name} must be None or a vocabulary index')
            elif name not in ('expand_v', 'tie_word_embeddings'):
                if type(value) is not int or value < (0 if name == 'sink_size' else 1):
                    raise ValueError(f'{name} has invalid integer geometry')
        if type(self.tie_word_embeddings) is not bool:
            raise ValueError('tie_word_embeddings must be explicit bool')
        if (type(self.expand_v) not in (float, int) or not math.isfinite(self.expand_v)
                or self.expand_v <= 0 or not float(self.head_dim * self.expand_v).is_integer()):
            raise ValueError('expand_v must yield a positive integral GDN value head width')
        if self.num_hidden_layers % 2:
            raise ValueError('Faithful scaled topology requires even depth and alternating GDN/LTE')
        if self.hidden_size % self.attention_heads or self.attention_heads % self.attention_kv_heads:
            raise ValueError('Attention width and query/KV head counts must divide evenly')
        width = self.hidden_size // self.attention_heads
        if width % 2:
            raise ValueError('Original rotary embedding requires an even attention head width')
        channels = 2 * width * self.attention_kv_heads
        for _ in range(3):
            channels //= 2
            if channels < self.attention_kv_heads or channels % self.attention_kv_heads:
                raise ValueError('Head width must support all three original grouped router convolutions')
        # Original centered CNN has radius 6; lazy decode needs a positive refresh interval.
        if self.window_size + 1 <= 12 or self.sink_size > self.buffer_size:
            raise ValueError('Require window_size >= 12 and sink_size <= buffer_size')


def scaled_config(source_root, *, scale, scaling):
    """Keep the published architecture/recipe except for explicitly supplied sizes."""
    if not isinstance(scaling, LaLTEScaling):
        raise TypeError('scaling must be LaLTEScaling')
    config = published_config(source_root, scale=scale)
    values = asdict(scaling)
    for name in ('window_size', 'buffer_size', 'sink_size'):
        config['attn'][name] = values.pop(name)
    config['attn']['num_heads'] = values.pop('attention_heads')
    config['attn']['num_kv_heads'] = values.pop('attention_kv_heads')
    config['attn']['layers'] = list(range(1, scaling.num_hidden_layers, 2))
    config.update(values)
    return config


def load_training_helpers(source_root):
    """Original helper functions; independently loadable for small CPU checks."""
    root = verify_source(source_root)
    spec = importlib.util.spec_from_file_location('_ssa_thesis_upstream_lte_utils', root / 'lte_utils.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model_classes(source_root):
    root = verify_source(source_root)
    for name, module in tuple(sys.modules.items()):
        if name == 'fla' or name.startswith('fla.'):
            file = getattr(module, '__file__', None)
            if file is None or not Path(file).resolve().is_relative_to(root / 'fla'):
                raise RuntimeError('A different fla backend is already imported; use a separate process')
    for package, required in (('torch', '2.7.0'), ('transformers', '4.49.0')):
        try:
            actual = importlib.metadata.version(package).split('+')[0]
        except importlib.metadata.PackageNotFoundError:
            actual = 'missing'
        if actual != required:
            raise RuntimeError(f'Published laLTE requires {package}=={required}; found {actual}')
    # Keep the pinned root first: upstream lazily imports fla kernels during forward.
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module('fla.models.hybrid_gated_deltanet.modeling_hybrid_gated_deltanet')
    except ImportError as error:
        raise RuntimeError('Install the upstream laLTE requirements in an isolated CUDA environment') from error
    if not Path(module.__file__).resolve().is_relative_to(root / 'fla'):
        raise RuntimeError('Imported laLTE model did not originate from the pinned checkout')
    return module.HybridGatedDeltaNetConfig, module.HybridGatedDeltaNetForCausalLM


class LaLTEBaseline(nn.Module):
    """The original model/config, including native prefill and recurrent cache paths.

The constructor keeps published geometry; from_scaled requires explicit sizes.
The caller sets device/dtype, train/eval mode and tokenization, and supplies
unshifted labels (upstream shifts) or a separately computed task loss.
"""
    def __init__(self, source_root, *, scale):
        super().__init__()
        self.source_root = verify_source(source_root)
        config = published_config(self.source_root, scale=scale)
        Config, Model = load_model_classes(self.source_root)
        self.reader = Model(Config(**config))

    @classmethod
    def from_scaled(cls, source_root, *, scale, scaling):
        """Original model with explicit scaled geometry; no benchmark preset implied."""
        config = scaled_config(source_root, scale=scale, scaling=scaling)
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.source_root = verify_source(source_root)
        Config, Model = load_model_classes(model.source_root)
        model.reader = Model(Config(**config))
        # Snapshot: upstream keeps `attn` by reference and writes `receptive_margin` into it on the
        # first forward (modeling_hybrid_gated_deltanet.py), which made a checkpoint's manifest
        # differ from a freshly built model's at resume.
        commit, adaptation = source_identity(model.source_root)
        model.manifest = dict(adaptation=adaptation, source_commit=commit,
                              published_scale=scale, scaling=asdict(scaling),
                              attention_layers=list(config['attn']['layers']), config=copy.deepcopy(config))
        return model

    def forward(self, input_ids, *, use_cache, labels=None, attention_mask=None, past_key_values=None, **kwargs):
        if labels is not None and use_cache:
            raise ValueError('Training labels require use_cache=False')
        return self.reader(input_ids=input_ids, labels=labels, attention_mask=attention_mask,
                           past_key_values=past_key_values, use_cache=use_cache, return_dict=True, **kwargs)

    def training_session(self, *, sequence_length, completed_steps):
        return LaLTETraining(self.reader, load_training_helpers(self.source_root),
                             sequence_length=sequence_length, completed_steps=completed_steps)


class LaLTETraining:
    """Call begin_step; add_loss/backward per microbatch; finish_step; optimizer.step.

Controller buffers are in reader.state_dict(). Restore those BEFORE constructing
this object with its saved state. Checkpoint only after the optimizer/scheduler.
"""
    def __init__(self, reader, helpers, *, sequence_length, completed_steps):
        if sequence_length <= 6 or completed_steps < 0:
            raise ValueError('Require sequence_length > 6 and nonnegative completed_steps')
        self.reader, self.helpers, self.sequence_length = reader, helpers, sequence_length
        self.state = SimpleNamespace(step=completed_steps)
        self.logger = logging.getLogger(__name__)
        self.pending, self.length = None, None
        job = SimpleNamespace(training=SimpleNamespace(seq_len=sequence_length))
        helpers.initialize_lte(reader, self.state, job, self.logger)

    def begin_step(self):
        if self.pending is not None:
            raise RuntimeError('Finish the current step before beginning another')
        self.state.step += 1
        self.pending = self.helpers.prepare_lte_step(self.reader, self.state, self.logger)
        self.length = None
        return self.state.step

    def add_loss(self, output, *, task_loss=None):
        """Add unchanged all-mature-token router loss to native or caller task loss."""
        if self.pending is None:
            raise RuntimeError('begin_step must precede each training forward')
        if task_loss is not None:
            if not isinstance(task_loss, Tensor) or task_loss.ndim != 0 or not task_loss.requires_grad:
                raise ValueError('task_loss must be a scalar differentiable tensor')
            if output.loss is not None:
                raise ValueError('Call the model with labels=None when supplying task_loss')
            output.loss = task_loss
        length = self.helpers.apply_lte_loss(output, self.pending)
        if self.length is not None and self.length != length:
            raise ValueError('The published recipe requires equal microbatch sequence lengths')
        self.length = length
        return output.loss

    def finish_step(self, *, parallel_dims, world_mesh):
        if self.pending is None or self.length is None:
            raise RuntimeError('At least one add_loss/backward is required before finish_step')
        metrics = self.helpers.update_lte_lambda(self.reader, self.state, self.pending, self.length,
                                                 parallel_dims, world_mesh, self.logger)
        self.pending = None
        return metrics

    def state_dict(self):
        if self.pending is not None:
            raise RuntimeError('Checkpoint only between completed training steps')
        return dict(sequence_length=self.sequence_length, completed_steps=self.state.step)
