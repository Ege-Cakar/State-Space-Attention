"""Causal evaluation through the unchanged pinned laLTE cache implementation.

Bootstrap policy is explicit; whole-prompt upstream prefill is not substituted
for sequential evaluation. CUDA validation remains required for native execution.
"""
from dataclasses import dataclass
import copy
import inspect
from pathlib import Path

import torch

from .thesis_lalte import LaLTEBaseline, load_model_classes
from .thesis_memory import tensor_memory


def _native_types(baseline):
    if type(baseline) is not LaLTEBaseline:
        raise TypeError('Require the pinned LaLTEBaseline')
    _,model = load_model_classes(baseline.source_root)  # Includes source and runtime guards.
    if type(baseline.reader) is not model:
        raise TypeError('Require the original native laLTE reader')
    from fla.models.utils import Cache
    from fla.layers import lte
    if Path(inspect.getfile(Cache)).resolve() != baseline.source_root/'fla/models/utils.py':
        raise ValueError('Native cache class originates from a different source')
    if not (lte.use_fast_decode and lte.use_flash_attn and lte.enforce_buffer_size):
        raise ValueError('Original native laLTE cache/evaluation dispatch flags are required')
    return Cache


def lalte_state_tensors(states, *, config, batch_size):
    """Exact exported native schema; this alone does not certify native execution."""
    if type(batch_size) is not int or batch_size < 1 or len(states) != config['num_hidden_layers']:
        raise ValueError('Require every native layer and a positive batch size')
    named = {}; a = config['attn']; B = batch_size
    def add(name,tensor,shape,dtype=None):
        if (not isinstance(tensor,torch.Tensor) or tuple(tensor.shape) != shape or
                (tensor.dtype != dtype if dtype is not None else not tensor.is_floating_point())):
            raise ValueError(f'{name}: unexpected shape or dtype')
        named[name] = tensor
    for i,state in enumerate(states):
        if (type(state) is not dict or set(state) != {'recurrent_state','conv_state','attn_state','ffn_state'}
                or state['ffn_state'] is not None):
            raise ValueError('Unknown native state fields require an updated inventory')
        p = f'layers.{i}.'
        if i in a['layers']:
            kv = state['attn_state']; W = a['window_size']+1; S = a['buffer_size']+W
            H = a['num_kv_heads']; D = config['hidden_size']//a['num_heads']
            if (state['recurrent_state'] is not None or state['conv_state'] is not None or
                    not isinstance(kv,tuple) or len(kv) != 7):
                raise ValueError('LTE requires its original seven-field attention state')
            for name,tensor,shape,dtype in zip(
                    ('key','value','score','offsets','blank_lengths','past_lengths'),
                    (*kv[:5],kv[6]),((B,S,H,D),(B,S,H,D),(B,S,H),(B,),(B,),(B,H)),
                    (None,None,None,torch.int64,torch.int32,torch.int32)):
                add(p+name,tensor,shape,dtype)
            if kv[0].dtype != kv[1].dtype or type(kv[5]) is not int or not 0 <= kv[5] < W:
                raise ValueError('LTE KV precision or recent-window cursor is invalid')
        else:
            H,K = config['num_heads'],config['head_dim']; V = int(K*config['expand_v'])
            HV = config.get('num_v_heads') or H
            add(p+'recurrent_state',state['recurrent_state'],(B,HV,K,V),torch.float32)
            conv = state['conv_state']
            if state['attn_state'] is not None or not isinstance(conv,(tuple,list)) or len(conv) != 3:
                raise ValueError('GDN requires only recurrence and three convolution states')
            for name,tensor,width in zip(('q','k','v'),conv,(H*K,H*K,HV*V)):
                add(p+'conv.'+name,tensor,(B,width,config['conv_size']))
    if len({t.device for t in named.values()}) != 1:
        raise ValueError('Native states must share one device')
    tensor_memory(named)
    return named


@dataclass
class LaLTECache:
    owner: object
    version: tuple
    context: int = 0
    batch_size: int | None = None
    prefix: torch.Tensor | None = None
    native: object = None


class LaLTEStreaming:
    def __init__(self, baseline, *, prefix_policy):
        if prefix_policy != 'uncached_until_window_and_sinks':
            raise ValueError('Choose prefix_policy=uncached_until_window_and_sinks explicitly')
        self.cache_type = _native_types(baseline)
        self.baseline = baseline; self._owner = object()
        self.config = self._configuration()
        a = self.config['attn']
        if a['window_size'] < 12 or not 0 <= a['sink_size'] <= a['buffer_size']:
            raise ValueError('Require the audited router radius, window and sink geometry')
        if (a['window_size']+1) % 64:
            raise ValueError('Original flash cache prefill requires (window_size+1) divisible by 64')
        self.bootstrap = max(a['window_size']+1,a['sink_size'])
        self.prefix_policy = prefix_policy

    def _configuration(self):
        cfg = self.baseline.reader.config
        value = copy.deepcopy(cfg.to_dict() if hasattr(cfg,'to_dict') else vars(cfg))
        # Upstream lazily writes this derived radius on its first forward.
        margin = value['attn'].pop('receptive_margin',None)
        if margin not in (None,7):
            raise ValueError('The original router receptive margin must be seven')
        return value

    def _version(self):
        return tuple((n,id(t),t._version,t.data_ptr(),str(t.device),str(t.dtype),tuple(t.shape))
                     for n,t in (*self.baseline.named_parameters(),*self.baseline.named_buffers()))

    def new_cache(self):
        return LaLTECache(self._owner,self._version())

    @torch.no_grad()
    def step(self, input_ids, cache):
        if type(cache) is not LaLTECache or cache.owner is not self._owner:
            raise ValueError('Cache owner differs from this adapter')
        if self.baseline.training:
            raise ValueError('Causal streaming requires eval mode')
        if self._configuration() != self.config or cache.version != self._version():
            raise ValueError('Model/configuration changed during the stream; start a fresh cache/adapter')
        if (input_ids.ndim != 2 or input_ids.shape[1] != 1 or input_ids.shape[0] < 1 or
                input_ids.dtype != torch.long or input_ids.device != next(self.baseline.parameters()).device or
                (cache.batch_size is not None and input_ids.size(0) != cache.batch_size)):
            raise ValueError('Require one int64 token per row on the model device, with a fixed batch')
        cache.batch_size = input_ids.size(0)
        if cache.native is None:
            prefix = input_ids.clone() if cache.prefix is None else torch.cat((cache.prefix,input_ids),1)
            cached = prefix.size(1) == self.bootstrap
            output = self.baseline(prefix,use_cache=cached,logits_to_keep=1)
            cache.prefix = None if cached else prefix
        else:
            output = self.baseline(input_ids,use_cache=True,past_key_values=cache.native,logits_to_keep=1)
        if output.past_key_values is not None:
            if type(output.past_key_values) is not self.cache_type or output.past_key_values.get_seq_length() != cache.context+1:
                raise ValueError('Native cache class/cursor differs from the expected consumed prefix')
            cache.native = output.past_key_values
        elif cache.context+1 >= self.bootstrap:
            raise RuntimeError('Native reader failed to return the requested cache')
        if output.logits.ndim != 3 or output.logits.shape[:2] != (cache.batch_size,1):
            raise RuntimeError('Original native output must project only the final token')
        cache.context += 1
        return output.logits[:,-1]

    @torch.no_grad()
    def prefill(self, input_ids, cache, *, return_all_logits=False):
        if input_ids.ndim != 2 or not input_ids.size(1) or type(return_all_logits) is not bool:
            raise ValueError('Require a nonempty prompt and explicit boolean output policy')
        logits = [] if return_all_logits else None
        for i in range(input_ids.size(1)):
            last = self.step(input_ids[:,i:i+1],cache)
            if logits is not None:
                logits.append(last)
        return torch.stack(logits,1) if logits is not None else last

    def state_tensors(self, cache):
        if type(cache) is not LaLTECache or cache.owner is not self._owner or cache.context < 1:
            raise ValueError('Require a populated cache from this owner')
        if set(vars(cache)) != {'owner','version','context','batch_size','prefix','native'}:
            raise ValueError('Unknown cache fields require an updated inventory')
        if cache.native is None:
            if (not isinstance(cache.prefix,torch.Tensor) or cache.prefix.dtype != torch.long or
                    cache.prefix.shape != (cache.batch_size,cache.context) or cache.context >= self.bootstrap):
                raise ValueError('Bootstrap IDs do not match the consumed context')
            return {'bootstrap_ids':cache.prefix}
        if cache.prefix is not None:
            raise ValueError('Initialized native cache must release bootstrap token storage')
        if type(cache.native) is not self.cache_type or cache.native.get_seq_length() != cache.context:
            raise ValueError('Native cache class/cursor differs')
        return lalte_state_tensors(tuple(cache.native),config=self.config,batch_size=cache.batch_size)

    def auxiliary_tensors(self):
        """Model buffers and plain rotary tables, separate from returned cache and weights."""
        tensors = dict(self.baseline.named_buffers())
        for name,module in self.baseline.named_modules():
            for field in ('_cos_cached','_sin_cached','_cos_k_cached','_sin_k_cached'):
                value = getattr(module,field,None)
                if isinstance(value,torch.Tensor):
                    tensors[f'{name}.{field}'] = value
        return tensors
