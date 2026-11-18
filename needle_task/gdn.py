"""Gated DeltaNet backbone with HOLA's surprise-evicted exact-KV cache (arXiv 2607.02303).

Per head (dh = d_model / H) the state is one bounded matrix following the gated delta rule

    e_t = v_t - a_t S_{t-1}^T k_t,   u_t = b_t e_t,   S_t = a_t S_{t-1} + k_t u_t^T,   o_t = S_t^T q_t

with q, k L2-normalized per head, b_t = sigmoid(.) and log a_t = -exp(A_log) softplus(. + dt_bias)
per head (Mamba2-style). `gdn_chunk_scan` evaluates the recurrence exactly by the gated UT
transform: everything that does not touch the carried state is precomputed for all chunks in
parallel, leaving one sequential pass of T/c small matmuls. The delta-rule write magnitude
u_t = b_t e_t falls out of that scan, so HOLA's parameter-free surprise score (`surprise`) and
the bounded top-w cache membership it induces (`cache_membership`) cost no extra state math.

With `evict != "none"` each layer also reads an exact-KV cache: every block boundary keeps the
top-w most surprising past tokens, and a query sees its own block causally plus those residents
plus a null sink, combined per head as `o_state + sigmoid(cache_gate) * o_cache` before the output
norm and gate. Selection is detached and recomputed every forward, so training stays teacher-forced
parallel. `evict="none"` is the pure-GDN arm (no cache parameters are used, though they are still
allocated so state dicts do not change shape). NoPE, no biases, tied embedding, mirroring
transformer.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import RMSNorm, SwiGLU


@dataclass(frozen=True)
class GDNConfig:
    vocab_size: int
    pad_id: int = 0
    max_seq_len: int = 1024
    n_layers: int = 12
    d_model: int = 768
    n_heads: int = 12
    d_ff: int = 2560
    dropout: float = 0.1
    conv_width: int = 4        # grouped causal conv on q,k,v
    gdn_chunk: int = 64        # scan chunk c: a numerics/speed knob, independent of gdn_block
    gdn_block: int = 8         # B, cache admission block (membership refreshes at block boundaries)
    cache_w: int = 64          # w, resident tokens per layer
    evict: str = "betae"       # surprise score: betae|enorm|bvnorm|recency, or "none" for pure GDN
    read_norm: str = "rms"     # cache-read q/k norm: "rms" (learned gamma) | "l2" (state-path unit vectors)
    gate_init: float = -4.0    # sigmoid(cache_gate) ~ 0.018 at init
    read_slab: int = 512       # query rows per masked-read slab


class HeadRMSNorm(RMSNorm):
    """RMSNorm at head granularity: a dh-sized weight over the last dim of [..., H, dh]."""


def gdn_chunk_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_alpha: torch.Tensor,
                   beta: torch.Tensor, chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact gated delta-rule scan by the UT transform. q,k,v [B,H,T,dh]; log_alpha,beta [B,H,T].

    With G_t = cumsum(log a) inside a chunk, S_t = e^{G_t} S_0 + sum_{s<=t} e^{G_t-G_s} k_s u_s^T,
    so the in-chunk writes solve the unit-lower-triangular system
    (I + diag(b) A) U = diag(b) V - diag(b) K^ S_0,  A_ts = e^{G_t-G_s}(k_t.k_s) strictly lower,
    K^_t = e^{G_t} k_t. Every exponent is e^{<=0}, so there is no overflow path.

    Returns (o_state, u = b*e), both [B,H,T,dh].
    """
    B, H, T, dh = v.shape
    npad = (-T) % chunk
    if npad:                                       # beta=0 / log_alpha=0 rows are exact state no-ops
        q, k, v = (F.pad(t, (0, 0, 0, npad)) for t in (q, k, v))
        log_alpha, beta = (F.pad(t, (0, npad)) for t in (log_alpha, beta))
    n = (T + npad) // chunk
    q, k, v = (t.view(B, H, n, chunk, dh) for t in (q, k, v))
    beta = beta.view(B, H, n, chunk, 1)
    G = log_alpha.view(B, H, n, chunk).cumsum(-1)
    tril = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    dec = (G[..., :, None] - G[..., None, :]).masked_fill(~tril, float("-inf")).exp()   # e^{G_t-G_s}, t>=s
    M = beta * (dec * (k @ k.transpose(-1, -2))).tril(-1)          # I + diag(b)A; unitriangular: diag unread
    rhs = beta * torch.cat([v, G[..., None].exp() * k], -1)        # diag(b)[V, K^]
    U0, W = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True).split(dh, -1)
    attn = dec * (q @ k.transpose(-1, -2))
    qdec = G[..., None].exp() * q
    kout = (G[..., -1:] - G)[..., None].exp() * k
    gc = G[..., -1, None, None].exp()
    S = v.new_zeros(B, H, dh, dh)
    o, u = [], []
    for i in range(n):
        ui = U0[:, :, i] - W[:, :, i] @ S
        o.append(qdec[:, :, i] @ S + attn[:, :, i] @ ui)
        S = gc[:, :, i] * S + kout[:, :, i].transpose(-1, -2) @ ui
        u.append(ui)
    unpad = lambda xs: torch.stack(xs, 2).view(B, H, n * chunk, dh)[:, :, :T]
    return unpad(o), unpad(u)


def surprise(u: torch.Tensor, beta: torch.Tensor, v: torch.Tensor, evict: str) -> torch.Tensor:
    """HOLA's write-time surprise score. u,v [B,H,T,dh], beta [B,H,T] -> m [B,T], detached.

    Frobenius norm over (H, dh) of the delta-rule write: the multi-head generalization of the
    paper's single-head b||e||. Fixed at write time, so membership is order-independent.
    """
    u, beta, v = u.detach(), beta.detach(), v.detach()
    b = beta[..., None]
    if evict == "betae":
        s = u
    elif evict == "enorm":
        s = torch.where(b > 0, u / b, torch.zeros_like(u))         # e = u/b; b == 0 only at pads
    elif evict == "bvnorm":
        s = b * v
    elif evict == "recency":
        return torch.arange(u.size(2), dtype=u.dtype, device=u.device)[None].expand(u.size(0), -1)
    else:
        raise ValueError(f"unknown evict mode {evict!r}")
    return s.pow(2).sum((1, 3)).sqrt()


def cache_membership(m: torch.Tensor, block: int, w: int, valid: torch.Tensor) -> torch.Tensor:
    """Resident token ids as of each block boundary. m,valid [B,T] -> [B,n_blocks,w] (-1 = empty).

    Boundary b keeps the top-w scores among strictly-past blocks, so block 0 is empty and every
    query in a block shares one membership set. Pads score -inf and are never admitted.
    """
    B, T = m.shape
    nb = -(-T // block)
    s = m.detach().masked_fill(~valid, float("-inf"))
    out = torch.full((B, nb, w), -1, dtype=torch.long, device=m.device)
    for b in range(1, nb):
        val, idx = s[:, :b * block].topk(min(w, b * block), dim=-1)
        out[:, b, :idx.size(1)] = torch.where(val > float("-inf"), idx, -1)
    return out


class GDNAttention(nn.Module):
    """Gated delta-rule state read, plus HOLA's bounded exact-KV cache read when evict != "none"."""

    def __init__(self, cfg: GDNConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        d, H = cfg.d_model, cfg.n_heads
        self.cfg, self.h, self.dh = cfg, H, d // H
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(3 * d, 3 * d, cfg.conv_width, groups=3 * d, bias=False)   # depthwise
        # ^ DELIBERATELY at PyTorch's default init (U(+-1/sqrt(fan_in)), std ~ 0.29): reference
        # Mamba/GDN implementations leave the short depthwise conv at default, and _init_weights
        # below covers only Linear/Embedding — the omission is a choice, not an oversight.
        self.beta_proj = nn.Linear(d, H, bias=False)
        self.dt_proj = nn.Linear(d, H, bias=False)
        self.A_log = nn.Parameter(torch.empty(H).uniform_(1.0, 16.0).log())
        dt = torch.empty(H).uniform_(math.log(1e-3), math.log(1e-1)).exp()   # Mamba2/fla: log-uniform in [1e-3,1e-1]
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))       # softplus(dt_bias) == dt
        self.o_norm = HeadRMSNorm(self.dh)
        self.gate = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        if cfg.evict != "none":                   # created for either read_norm: state_dict shape is fixed
            self.read_gq = nn.Parameter(torch.ones(d))
            self.read_gk = nn.Parameter(torch.ones(d))
            self.sink = nn.Parameter(torch.zeros(H))                         # null logit, sink value == 0
            self.cache_gate = nn.Parameter(torch.full((H,), cfg.gate_init))

    def project(self, x: torch.Tensor, valid: torch.Tensor):
        """Pre-scan tensors: q,k,v [B,H,T,dh] and log_alpha,beta [B,H,T], both 0 at pads."""
        B, T, _ = x.shape
        qkv = self.qkv(x).transpose(1, 2)
        qkv = F.silu(self.conv(F.pad(qkv, (self.cfg.conv_width - 1, 0)))).transpose(1, 2)   # causal
        q, k, v = qkv.reshape(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        keep = valid[:, None]
        beta = torch.sigmoid(self.beta_proj(x)).transpose(1, 2) * keep
        dt = F.softplus(self.dt_proj(x).transpose(1, 2) + self.dt_bias[:, None])
        log_alpha = -self.A_log.exp()[:, None] * dt * keep
        return F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, log_alpha, beta

    def read_proj(self, t: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        """Decoupled read norm. "l2" reuses the state path's unit vectors; RMSNorm's scale invariance
        makes it agree on direction and set the norm to ~sqrt(dh) -- the frozen tau=1 temperature."""
        if self.cfg.read_norm == "l2":
            return t
        return gamma.view(1, self.h, 1, self.dh) * t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6)

    def cache_read(self, q, k, v, members, valid):
        """Masked softmax over {in-block causal band} u {top-w residents} u {null sink}, in query slabs.
        read_slab bounds the FORWARD transient only: every slab's softmax output is saved for
        backward, so training retains ~B*H*T*(T+1) floats per layer (~10 GB at T~3086, B=64,
        fp32) regardless of slab size — --grad-checkpoint is MANDATORY at long context."""
        B, H, T, dh = v.shape
        blk, slab = self.cfg.gdn_block, self.cfg.read_slab or T
        qr = self.read_proj(q, self.read_gq)
        kr = self.read_proj(k, self.read_gk)
        kj = torch.arange(T, device=q.device)
        o = []
        for s0 in range(0, T, slab):
            tq = kj[s0:s0 + slab]
            S = tq.numel()
            band = (kj <= tq[:, None]) & (kj // blk == (tq // blk)[:, None])      # [S,T]
            mask = torch.zeros(B, S, T + 1, dtype=torch.bool, device=q.device)
            mask[..., :T] = band & valid[:, None, :]                              # pad keys never visible
            mem = members[:, tq // blk]                                           # [B,S,w]
            mask.scatter_(2, torch.where(mem >= 0, mem, T), True)                 # -1 lands on the sink column
            mask[..., T] = True                                                   # sink: every row has one key
            # l2 mode reads by plain cosine (unit vectors, NO 1/sqrt(dh)): with the divisor the
            # logits were capped at 1/sqrt(dh) ~ 1/8, softmax ~ uniform, and the ablation lost
            # to the RMS read by construction rather than by measurement
            scale = 1.0 if self.cfg.read_norm == "l2" else dh ** 0.5
            logits = qr[:, :, s0:s0 + S] @ kr.transpose(-1, -2) / scale
            logits = torch.cat([logits, self.sink.view(1, H, 1, 1).expand(B, H, S, 1)], -1)
            a = torch.softmax(logits.masked_fill_(~mask[:, None], float("-inf")), -1)
            o.append(a[..., :T] @ v)                                              # drop sink: its value == 0
        return torch.cat(o, 2)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, want_stats: bool = False):
        B, T, _ = x.shape
        q, k, v, log_alpha, beta = self.project(x, valid)
        o, u = gdn_chunk_scan(q, k, v, log_alpha, beta, self.cfg.gdn_chunk)
        stats = None
        if self.cfg.evict != "none":
            with torch.no_grad():                     # selection is not learned; recomputed every forward
                m = surprise(u, beta, v, self.cfg.evict).masked_fill(~valid, float("-inf"))
                members = cache_membership(m, self.cfg.gdn_block, self.cfg.cache_w, valid)
            cg = torch.sigmoid(self.cache_gate)
            o = o + cg.view(1, -1, 1, 1) * self.cache_read(q, k, v, members, valid)
            if want_stats:
                stats = dict(m=m, members=members, gate=cg.detach())
        o = self.o_norm(o.transpose(1, 2)) * F.silu(self.gate(x)).view(B, T, self.h, self.dh)
        return self.out(o.reshape(x.shape)), stats


class GDNBlock(nn.Module):
    def __init__(self, cfg: GDNConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.attn = GDNAttention(cfg)
        self.ffn = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, want_stats: bool = False):
        a, stats = self.attn(self.attn_norm(x), valid, want_stats)
        x = x + a
        return x + self.ffn(self.ffn_norm(x)), stats


class GDNModel(nn.Module):
    def __init__(self, cfg: GDNConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(GDNBlock(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.apply(self._init_weights)      # raw Parameters (A_log, dt_bias, sink, gate) keep their own init

    def forward(self, input_ids: torch.Tensor, grad_checkpoint: bool = False, return_stats: bool = False):
        if input_ids.size(1) > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {input_ids.size(1)} exceeds max_seq_len={self.cfg.max_seq_len}")
        valid = input_ids != self.cfg.pad_id
        x = self.drop(self.tok_emb(input_ids))
        stats = []
        for block in self.blocks:                         # checkpointing: keep only the [B,L,d] block
            if grad_checkpoint and torch.is_grad_enabled():                # boundaries, recompute block
                x, s = torch.utils.checkpoint.checkpoint(block, x, valid, return_stats, use_reentrant=False)
            else:
                x, s = block(x, valid, return_stats)
            stats.append(s)
        logits = F.linear(self.norm(x), self.tok_emb.weight)
        if return_stats:
            return logits, stats if self.cfg.evict != "none" else None
        return logits

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


def build_gdn_model(*, vocab_size: int, pad_id: int, max_seq_len: int = 1024, n_layers: int = 12,
                    d_model: int = 768, n_heads: int = 12, d_ff: int = 2560, dropout: float = 0.1,
                    gdn_chunk: int = 64, gdn_block: int = 8, gdn_cache_w: int = 64,
                    gdn_evict: str = "betae", gdn_read: str = "rms", **_ignored):
    return GDNModel(GDNConfig(
        vocab_size=vocab_size, pad_id=pad_id, max_seq_len=max_seq_len, n_layers=n_layers,
        d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout, gdn_chunk=gdn_chunk,
        gdn_block=gdn_block, cache_w=gdn_cache_w, evict=gdn_evict, read_norm=gdn_read,
    ))
