"""A Hugging Face Qwen3 causal LM as a frozen SSA reader with a fresh token scorer (the Qwen3 scorer retrofit).

The reader is an adapter, not a copy: it exposes Qwen's own modules under the names the SSA code drives
(ssa_parallel.forward_parallel / frozen_features, experiments.token_train.token_step): tok, drop, blocks[i].n1,
.n2, .ffn, .attn.qkv, .attn.storage, .attn.out, norm, seg, cfg.

Why this is exact (transformers 4.57.6, models/qwen3/modeling_qwen3.py):
  * Block: x + o_proj(attn(input_layernorm(x))), then x + mlp(post_attention_layernorm(x)); the same pre-norm
    order as SSABlock. Qwen3RMSNorm is weight * x * rsqrt(mean(x^2) + eps), as ours.
  * MLP: down_proj(silu(gate_proj(x)) * up_proj(x)), our SwiGLU with w1 = gate, w3 = up, w2 = down.
  * Attention: q_proj -> per-head RMSNorm (q_norm, over head_dim) and k_proj -> k_norm happen BEFORE RoPE, so
    they live inside the qkv adapter. Keys and values have num_key_value_heads heads; query head j reads
    key-value head j // groups (repeat_kv), so each is repeated across its group. Scale head_dim ** -0.5, no
    biases, RoPE x * cos + rotate_half(x) * sin with rotate_half = (-x2, x1) and inv_freq = theta ** (-2i / dim):
    our apply_rope / rope_tables.
  * Head: lm_head is tied to embed_tokens, and forward_parallel computes F.linear(norm(x), tok.weight).
Requirements checked at construction: head_dim * num_attention_heads == hidden_size (true for Qwen3-1.7B, not
for Qwen3-0.6B), full attention in every layer, no attention bias or dropout, SiLU, tied head.

The expanded keys and values are what SSA stores, so the persistent state counts num_attention_heads heads; a
deployment cache could store the num_key_value_heads distinct ones.
"""
from dataclasses import replace

import torch
from torch import nn

from ..ssa import SSAConfig
from ..ssa_parallel import TokenScorer
from .models import LocalLM

SCORER_400M = dict(dim=640, layers=2, age_gain=0., pos_feats=False)   # the 400M SSA's scorer


class QwenQKV(nn.Module):
    """[..., d] -> [..., 3 * H * head_dim], laid out (q, k, v) x H x head_dim as forward_parallel views it."""

    def __init__(self, attn):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.q_norm, self.k_norm = attn.q_proj, attn.k_proj, attn.v_proj, attn.q_norm, attn.k_norm
        self.head_dim, self.groups = attn.head_dim, attn.num_key_value_groups

    def forward(self, x):
        heads = lambda t: t.unflatten(-1, (-1, self.head_dim))
        q = self.q_norm(heads(self.q_proj(x)))
        k = self.k_norm(heads(self.k_proj(x))).repeat_interleave(self.groups, -2)
        v = heads(self.v_proj(x)).repeat_interleave(self.groups, -2)
        return torch.stack((q, k, v), -3).flatten(-3)


class QwenAttention(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.qkv, self.out = QwenQKV(attn), attn.o_proj

    def storage(self, *tensors):
        return tensors


class QwenBlock(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.n1, self.n2, self.ffn, self.attn = layer.input_layernorm, layer.post_attention_layernorm, layer.mlp, QwenAttention(layer.self_attn)


class QwenSSAReader(nn.Module):
    """Frozen reader over `hf` (a Qwen3ForCausalLM) with memory layout (mem_chunks, window_chunks, chunk_size)."""

    def __init__(self, hf, *, mem_chunks, window_chunks, chunk_size=16):
        super().__init__()
        c = hf.config; head_dim = getattr(c, 'head_dim', c.hidden_size // c.num_attention_heads)
        if (c.model_type != 'qwen3' or head_dim * c.num_attention_heads != c.hidden_size or c.attention_bias
                or c.attention_dropout or c.hidden_act != 'silu' or set(c.layer_types) != {'full_attention'}
                or c.num_attention_heads % c.num_key_value_heads
                or hf.lm_head.bias is not None or not torch.equal(hf.lm_head.weight, hf.model.embed_tokens.weight)):
            raise ValueError('Unsupported Qwen3 configuration for the SSA reader')
        pad = c.pad_token_id if c.pad_token_id is not None else c.eos_token_id
        self.cfg = SSAConfig(vocab_size=c.vocab_size, pad_id=pad if isinstance(pad, int) else pad[0],
            max_seq_len=c.max_position_embeddings, n_layers=c.num_hidden_layers, d_model=c.hidden_size,
            n_heads=c.num_attention_heads, d_ff=c.intermediate_size, dropout=0., rope_theta=float(c.rope_theta),
            chunk_size=chunk_size, mem_chunks=mem_chunks, window_chunks=window_chunks, seg_bias=False)
        self.tok, self.drop, self.norm = hf.model.embed_tokens, nn.Identity(), hf.model.norm
        self.blocks = nn.ModuleList(QwenBlock(layer) for layer in hf.model.layers)
        self.seg = nn.Parameter(torch.zeros(mem_chunks, c.hidden_size))   # unread (seg_bias False); the trainer counts it
        self.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)                           # frozen: never leaves evaluation mode


class QwenSSALM(LocalLM):
    """LocalLM's SSA interface (reader, scorer, token_step forward) over a frozen Qwen3 reader. Only the scorer
    has trainable parameters."""

    def __init__(self, hf, *, mem_chunks, window_chunks, chunk_size=16, scorer=SCORER_400M):
        nn.Module.__init__(self)
        self.architecture = 'ssa'
        self.reader = QwenSSAReader(hf, mem_chunks=mem_chunks, window_chunks=window_chunks, chunk_size=chunk_size)
        self.scorer = TokenScorer(replace(self.reader.cfg, dropout=0.), **scorer)


def load(name, *, mem_chunks, window_chunks, revision=None, cache_dir=None, dtype=torch.float32, **kwargs):
    """QwenSSALM from Hugging Face weights. float32 by default: the trainers and evaluators cast with autocast,
    and the float32 scorer reads the reader's token embeddings directly."""
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(name, revision=revision, cache_dir=cache_dir, torch_dtype=dtype)
    return QwenSSALM(hf, mem_chunks=mem_chunks, window_chunks=window_chunks, **kwargs)
