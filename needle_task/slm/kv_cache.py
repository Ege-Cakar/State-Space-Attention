"""KV-cache greedy decoding for the 400M Transformers and the official GDN/HOLA models. The prompt runs
once; each generated token is then one step from the cached state. Same contract as evaluate.greedy_generate (full-prefix recompute), against which it is validated;
SSA keeps cached_decode.

  Transformer  K/V cache (kv_evict's decoder under 'full', which never evicts). The prefill makes the
               native attention call: is_causal, or the native window mask for windowed models; each
               decode step attends over the cache under the same window rule.
  GDN / HOLA   the pinned backend's own cache (use_cache / past_key_values), fed the same all-ones
               attention mask as the native forward.
"""
from contextlib import nullcontext

import torch

from .kv_evict import EvictingDecoder
from .models import LocalLM, OfficialLM


def _transformer(model):
    cache = EvictingDecoder(model, 'full')

    def step(ids):
        hidden = cache._layers(ids, dense=cache.length == 0 and not cache.window)
        return cache._logits(hidden[:, -1:])[:, -1]
    return step


def _official(model):
    state = dict(cache=None, length=0)

    def step(ids):
        state['length'] += ids.size(1)
        mask = torch.ones(1, state['length'], dtype=torch.bool, device=ids.device)
        out = model.reader(input_ids=ids, attention_mask=mask, past_key_values=state['cache'],
                           use_cache=True, return_dict=True, logits_to_keep=1)
        state['cache'] = out.past_key_values
        return out.logits[:, -1]
    return step


def kv_cache_greedy_generate(model, input_ids, *, max_new_tokens, context_limit, device, attention_mask=None):
    """Greedy tokens as evaluate.greedy_generate would produce them, from a KV/recurrent cache."""
    if type(model) is LocalLM and model.architecture == 'transformer': make = _transformer
    elif type(model) is OfficialLM: make = _official
    else: raise ValueError('KV-cache decoding covers LocalLM Transformers and official GDN/HOLA; SSA uses cached_decode')
    if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError('max_new_tokens must be a positive integer')
    sequences = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    sequences = sequences[None] if sequences.ndim == 1 else sequences
    if sequences.ndim != 2 or sequences.shape[0] != 1 or not sequences.shape[1]:
        raise ValueError('KV-cache decoding takes one nonempty prompt')
    if sequences.shape[1] + max_new_tokens > context_limit:
        raise ValueError('Prompt plus requested generation exceeds context_limit; truncation is forbidden')
    if attention_mask is not None and not torch.as_tensor(attention_mask, dtype=torch.bool).all():
        raise ValueError('Generic generation currently requires unpadded, fully valid prompts')
    precision = getattr(model, 'evaluation_precision', 'float32')
    if precision == 'bfloat16' and sequences.device.type != 'cuda':
        raise ValueError('bfloat16 evaluation requires CUDA inputs')
    context = torch.autocast('cuda', dtype=torch.bfloat16) if precision == 'bfloat16' else nullcontext()
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), context:
            step = make(model); logits = step(sequences)
            for i in range(max_new_tokens):
                token = logits.argmax(-1, keepdim=True)
                sequences = torch.cat((sequences, token), 1)
                if i + 1 < max_new_tokens: logits = step(token)
    finally:
        model.train(was_training)
    return {'sequences': sequences, 'strategy': 'kv_cache', 'demonstrates_bounded_inference_allocation': False}
