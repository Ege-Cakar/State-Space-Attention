"""Evaluation-only diagnostic: does the 400M SSA's perplexity rise from 2K to 8K
come from query-to-key distances beyond its 2K pretraining length?

SSA keeps each retained chunk at its original RoPE position, so distances grow with the context. Under a
cap, a key chunk that starts more than `cap` tokens before the query chunk is read as if it started exactly
`cap` tokens before it (offsets within the chunk kept). No query-key distance then exceeds cap + C - 1:
cap = 2,032 with C = 16 allows at most 2,047, the longest distance in 2K pretraining, and changes nothing
for sequences of 2,048 tokens or fewer. Eviction is untouched (the scorer reads raw token embeddings). The
same cap applied to a full-attention Transformer gives the comparison.
"""
from contextlib import contextmanager, nullcontext
import math

import torch
from torch.nn import functional as F

from .. import ssa_parallel
from ..transformer import rotate_half
from .models import LocalLM


@contextmanager
def ssa_memory_distance_cap(cap):
    """Read SSA memory under `cap` (ssa_parallel.MEMORY_DISTANCE_CAP) inside the block."""
    previous, ssa_parallel.MEMORY_DISTANCE_CAP = ssa_parallel.MEMORY_DISTANCE_CAP, cap
    try: yield
    finally: ssa_parallel.MEMORY_DISTANCE_CAP = previous


def capped_positions(query_chunk_start, key_positions, cap, chunk):
    """Key positions seen from the query chunk: max(key chunk start, query chunk start - cap) + offset."""
    offset = key_positions % chunk
    return (key_positions - offset).clamp(min=query_chunk_start - cap) + offset


def transformer_logits(model, ids, cap, chunk=16):
    """The native full-attention Transformer forward, with key positions capped per query chunk."""
    r = model.reader; c = r.cfg
    if type(model) is not LocalLM or model.architecture != 'transformer' or c.attention_window \
            or c.attention_mode != 'standard' or c.input_conv_width or model.training:
        raise ValueError('The capped Transformer forward covers evaluation of full-attention standard Transformers')
    T, dev = ids.size(1), ids.device
    positions = torch.arange(T, device=dev)
    x = r.tok_emb(ids)
    for block in r.blocks:
        a = block.attn

        def rope(t, p):
            freqs = torch.outer(p.float(), a.rope.inv_freq.to(dev)); emb = torch.cat((freqs, freqs), -1)
            return t * emb.cos().to(t.dtype) + rotate_half(t) * emb.sin().to(t.dtype)
        q, k, v = a.qkv(block.attn_norm(x)).view(1, T, 3, a.n_heads, a.head_dim).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, scale, ys = rope(q, positions), a.attention_multiplier / math.sqrt(a.head_dim), []
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            keys = rope(k[:, :, :e], capped_positions(s, positions[:e], cap, chunk))
            ys.append(F.scaled_dot_product_attention(q[:, :, s:e], keys, v[:, :, :e], scale=scale,
                                                     attn_mask=positions[s:e, None] >= positions[None, :e]))
        x = x + a.out(torch.cat(ys, 2).transpose(1, 2).reshape(1, T, -1))
        x = x + block.ffn(block.ffn_norm(x))
    return F.linear(r.norm(x), r.tok_emb.weight)


def position_nll(model, corpus, *, context, device, cap=None):
    """evaluate.heldout_nll's windows (consecutive `context`-token windows, one at a time), with the NLL
    summed per target position in the window: (nll[context], targets[context]). cap=None runs the
    evaluator's own forward; otherwise SSA memory or Transformer keys are read under the cap."""
    from .evaluate import _forward
    precision = getattr(model, 'evaluation_precision', 'float32')
    autocast = torch.autocast('cuda', dtype=torch.bfloat16) if precision == 'bfloat16' else nullcontext()
    ssa = type(model) is LocalLM and model.architecture == 'ssa'
    nll = torch.zeros(context, dtype=torch.float64); targets = torch.zeros(context, dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for offset in range(0, len(corpus.tokens), context):
                count = min(context, len(corpus.tokens) - offset)
                ids, labels, mask = (t.to(device) for t in corpus.batch(offset, 1, context, count))
                if cap is None: logits = _forward(model, ids, mask)
                elif ssa:
                    with ssa_memory_distance_cap(cap): logits = _forward(model, ids, mask)
                else:
                    with autocast: logits = transformer_logits(model, ids, cap)
                shifted = labels[0, 1:]; valid = shifted != -100
                loss = F.cross_entropy(logits[0, :-1].float(), shifted.clamp(min=0), reduction='none')
                nll[1:] += torch.where(valid, loss, 0.).double().cpu(); targets[1:] += valid.cpu()
    finally:
        model.train(was_training)
    return nll, targets
