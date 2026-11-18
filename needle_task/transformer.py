from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    max_seq_len: int = 1024
    n_layers: int = 12
    d_model: int = 768
    n_heads: int = 12
    d_ff: int = 2560
    dropout: float = 0.1
    rope_theta: float = 10_000.0
    attention_window: int = 0  # Keys per query, including self; 0 preserves full attention.
    attention_mode: str = 'standard'
    attention_multiplier: float = 1.0
    input_conv_width: int = 0        # >0: causal depthwise convolution over the embeddings (local n-gram mixer)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        inv = theta ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, seq_len: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))
        emb = torch.cat((freqs, freqs), dim=-1)[None, None]
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.rope = RotaryEmbedding(self.head_dim, cfg.rope_theta)
        if cfg.attention_mode not in ('standard', 'norm_softmax'):
            raise ValueError('Unknown attention normalization')
        if not math.isfinite(cfg.attention_multiplier) or cfg.attention_multiplier <= 0:
            raise ValueError('Attention multiplier must be finite and positive')
        if type(cfg.attention_window) is not int or cfg.attention_window < 0:
            raise ValueError('Attention window must be a nonnegative integer')
        if cfg.attention_window and cfg.attention_mode != 'standard':
            raise ValueError('Fixed windows require standard attention')
        self.attention_window = cfg.attention_window
        self.attention_mode = cfg.attention_mode
        self.attention_multiplier = cfg.attention_multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        cos, sin = self.rope(seq_len, x.device, q.dtype)
        q, k = (q * cos + rotate_half(q) * sin), (k * cos + rotate_half(k) * sin)
        if self.attention_window and seq_len > self.attention_window:
            positions = torch.arange(seq_len, device=x.device)
            distance = positions[:, None] - positions[None, :]
            allowed = (distance >= 0) & (distance < self.attention_window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                dropout_p=self.drop.p if self.training else 0.,
                scale=self.attention_multiplier / math.sqrt(self.head_dim))
        elif self.attention_mode == 'norm_softmax':
            from .attention_controls import norm_softmax_attention
            y = norm_softmax_attention(q, k, v, self.drop.p if self.training else 0.0)
        elif self.attention_multiplier != 1:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0,
                                               is_causal=True, scale=self.attention_multiplier / math.sqrt(self.head_dim))
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(bsz, seq_len, dim))


class CausalDepthwiseConv(nn.Module):
    """Residual causal depthwise convolution: every position sees its previous width-1 embeddings."""
    def __init__(self, dim: int, width: int):
        super().__init__()
        if width < 2:
            raise ValueError("input_conv_width must be at least 2")
        self.width = width
        self.conv = nn.Conv1d(dim, dim, width, groups=dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(F.pad(x.transpose(1, 2), (self.width - 1, 0))).transpose(1, 2)


class SwiGLU(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ffn = SwiGLU(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class TransformerLM(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.conv = None
        if cfg.input_conv_width:                          # forked RNG: the blocks' initialization draws
            with torch.random.fork_rng(devices=[]):      # are identical with and without the option
                self.conv = CausalDepthwiseConv(cfg.d_model, cfg.input_conv_width)
        self.apply(self._init_weights)

    def forward(self, input_ids: torch.Tensor, grad_checkpoint: bool = False, return_hidden: bool = False):
        if input_ids.size(1) > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {input_ids.size(1)} exceeds max_seq_len={self.cfg.max_seq_len}")
        x = self.drop(self.tok_emb(input_ids))
        if self.conv is not None:
            x = self.conv(x)
        for block in self.blocks:                         # checkpointing: keep only the [B,L,d] block
            if grad_checkpoint and torch.is_grad_enabled():                # boundaries, recompute block
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)  # internals in backward
            else:
                x = block(x)
        hidden = self.norm(x)
        logits = F.linear(hidden, self.tok_emb.weight)
        return (logits, hidden) if return_hidden else logits

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


def num_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
