"""State Space Attention (v0) -- ARCHIVED reference implementation.

Semantics oracle only: the readable copy-per-step formulation (out-of-place
[B, M, ...] bank updates, so autograd retains every step's bank version) that
the fast paths are certified against. Do not train with this; use
needle_task/ssa.py (same math, append-only store + index membership) or
needle_task/ssa_parallel.py.

Streaming, per chunk k (window = w chunks, memory = M chunks):
  1. process chunk k, attending to (current memory + window + itself);
  2. push chunk k into the window; the chunk that falls out becomes a candidate;
  3. admit the candidate: if memory has room keep it, else re-score all M+1 and
     drop the argmin (hard top-M via the two-softmax STE).

Memory is per-example (different sequences keep different chunks), so it lives in
[B, M, ...] tensors updated by out-of-place gather/scatter.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import RMSNorm, SwiGLU, rotate_half


@dataclass(frozen=True)
class SSAConfig:
    vocab_size: int
    pad_id: int = 0
    max_seq_len: int = 1024
    n_layers: int = 12
    d_model: int = 768
    n_heads: int = 12
    d_ff: int = 2560
    dropout: float = 0.1
    rope_theta: float = 10_000.0
    chunk_size: int = 16            # C; set 1 for token-level units
    mem_chunks: int = 64            # M, long-term memory capacity (chunks)
    window_chunks: int = 4          # w; local window spans w*C recent tokens
    ste_temp: float = 1.0           # T in the selection softmax
    position_mode: str = "original"  # "original" | "reindex"
    evict_mode: str = "learned"     # "learned" (scorer) | "recency" (drop-oldest heuristic baseline, no scorer)


def rope_tables(pos: torch.Tensor, head_dim: int, theta: float, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin for arbitrary position ids. pos [...,S] -> [...,S,head_dim]."""
    inv = theta ** (-torch.arange(0, head_dim, 2, device=pos.device).float() / head_dim)
    freqs = pos.float()[..., None] * inv
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class SSAAttention(nn.Module):
    """Per-layer read: query chunk attends to [memory ++ window ++ itself].

    Keys arrive un-roped and are roped here at their chosen positions, so the same
    cached KV serves both position modes. Memory keys carry a learned per-slot
    segment embedding (the "different chunk / lost context" signal) and a backward-
    only STE weight `mem_w` (==1 in the forward, so the read is plain attention).
    """

    def __init__(self, cfg: SSAConfig):
        super().__init__()
        self.h = cfg.n_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.theta = cfg.rope_theta
        self.p = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, q_pos, mem_k, mem_v, mem_pos, mem_valid, mem_w, mem_seg, win_k, win_v, win_pos):
        B, C, d = x.shape
        H, Dh = self.h, self.dh
        dt = x.dtype
        q, k_self, v_self = self.qkv(x).view(B, C, 3, H, Dh).permute(2, 0, 3, 1, 4)  # each [B,H,C,Dh]
        qcos, qsin = rope_tables(q_pos, Dh, self.theta, dt)                          # [C,Dh]
        qr = apply_rope(q, qcos, qsin)

        keys, vals, weights, valids = [], [], [], []
        if mem_k.size(2) > 0:                                                        # memory
            mcos, msin = rope_tables(mem_pos, Dh, self.theta, dt)                    # [B,Mc,Dh]
            keys.append(apply_rope(mem_k, mcos[:, None], msin[:, None]) + mem_seg)
            vals.append(mem_v); weights.append(mem_w); valids.append(mem_valid)
        if win_k.size(2) > 0:                                                        # window
            wcos, wsin = rope_tables(win_pos, Dh, self.theta, dt)                    # [Wc,Dh]
            keys.append(apply_rope(win_k, wcos, wsin)); vals.append(win_v)
            weights.append(x.new_ones(B, win_k.size(2)))
            valids.append(torch.ones(B, win_k.size(2), dtype=torch.bool, device=x.device))
        keys.append(apply_rope(k_self, qcos, qsin)); vals.append(v_self)             # self
        weights.append(x.new_ones(B, C))
        valids.append(torch.ones(B, C, dtype=torch.bool, device=x.device))

        K, V = torch.cat(keys, dim=2), torch.cat(vals, dim=2)                        # [B,H,Nk,Dh]
        key_w, key_valid = torch.cat(weights, dim=1), torch.cat(valids, dim=1)       # [B,Nk]
        Nk = K.size(2)
        logits = (qr @ K.transpose(-1, -2)) / (Dh ** 0.5)                            # [B,H,C,Nk]
        neg = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(~key_valid[:, None, None, :], neg)
        causal = torch.triu(torch.ones(C, C, dtype=torch.bool, device=x.device), 1)  # self keys are the last C
        logits[..., Nk - C:] = logits[..., Nk - C:].masked_fill(causal, neg)
        a = F.dropout(torch.softmax(logits, dim=-1), self.p, self.training)
        a = a * key_w[:, None, None, :]                                              # STE weight (forward ==1)
        out = (a @ V).transpose(1, 2).reshape(B, C, d)
        return self.out(out), (k_self, v_self)


class SSABlock(nn.Module):
    def __init__(self, cfg: SSAConfig):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = SSAAttention(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)                                # the baseline transformer's own module

    def forward(self, x, *args):
        a, kv = self.attn(self.n1(x), *args)
        x = x + a
        return x + self.ffn(self.n2(x)), kv


class ScorerMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.h, self.dh, self.p = n_heads, d_model // n_heads, dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, N, d = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, N, d))


class Scorer(nn.Module):
    """One full-attention block over [M residents + candidate + window] tokens (no
    pooling) plus a learned scoring (CLS) token per scored chunk -> one score each."""

    def __init__(self, cfg: SSAConfig):
        super().__init__()
        d, self.M = cfg.d_model, cfg.mem_chunks
        self.seg = nn.Embedding(cfg.mem_chunks + 2, d)        # 0..M scored chunks, M+1 window
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        self.n1 = RMSNorm(d); self.attn = ScorerMHA(d, cfg.n_heads, cfg.dropout)
        self.n2 = RMSNorm(d); self.ffn = SwiGLU(cfg)
        self.head = nn.Linear(d, 1, bias=False)

    def forward(self, res_h, cand_h, win_h):
        B, _, C, d = res_h.shape
        scored = torch.cat([res_h, cand_h], dim=1)            # [B,M+1,C,d]
        ns = scored.size(1)
        ids = torch.arange(ns, device=res_h.device)
        scored = scored + self.seg(ids)[None, :, None, :]
        toks = [scored.reshape(B, ns * C, d)]
        if win_h.size(1) > 0:
            wn = win_h.size(1)
            wseg = self.seg(torch.full((wn,), self.M + 1, device=res_h.device))
            toks.append((win_h + wseg[None, :, None, :]).reshape(B, wn * C, d))
        cls = (self.cls + self.seg(ids))[None].expand(B, ns, d)
        x = torch.cat([cls] + toks, dim=1)
        x = x + self.attn(self.n1(x))
        x = x + self.ffn(self.n2(x))
        return self.head(x[:, :ns]).squeeze(-1)               # [B,M+1]


def _gather1(t: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Gather slots along dim 1. t [B,M+1,...], keep [B,M] -> [B,M,...]."""
    idx = keep.view(keep.shape + (1,) * (t.dim() - 2)).expand(-1, -1, *t.shape[2:])
    return t.gather(1, idx)


def _set1(t: torch.Tensor, idx: int, val: torch.Tensor) -> torch.Tensor:
    """Out-of-place write of `val` [B,...] into slot `idx` along dim 1."""
    return torch.cat([t[:, :idx], val.unsqueeze(1), t[:, idx + 1:]], dim=1)


class SSAModel(nn.Module):
    def __init__(self, cfg: SSAConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(SSABlock(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.scorer = Scorer(cfg)
        self.seg = nn.Parameter(torch.zeros(cfg.mem_chunks, cfg.d_model))  # memory key segment emb
        self.sample_temp = 1.0   # GRPO eviction-sampling temperature (set by the trainer; higher = more divergence)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def _mem_positions(self, mem_pos, mem_n, k):
        """Token-level key positions for the memory, [B, M*C]."""
        cfg = self.cfg
        B, M, C, w = mem_pos.size(0), cfg.mem_chunks, cfg.chunk_size, cfg.window_chunks
        off = torch.arange(C, device=mem_pos.device)
        if cfg.position_mode == "reindex":                    # compact slots just before the window
            win_start = (k - min(k, w)) * C
            starts = win_start - (M - torch.arange(M, device=mem_pos.device)) * C
            return (starts[:, None] + off).reshape(1, M * C).expand(B, M * C)
        return (mem_pos[:, :, None] + off).reshape(B, M * C)   # preserve original positions

    def forward(self, input_ids: torch.Tensor, oracle_keep: torch.Tensor | None = None, sample_evict: bool = False, return_trace: bool = False, return_select: bool = False):
        cfg = self.cfg
        B, L = input_ids.shape
        C, H, Lyr, M, w = cfg.chunk_size, cfg.n_heads, cfg.n_layers, cfg.mem_chunks, cfg.window_chunks
        Dh, dev = cfg.d_model // H, input_ids.device
        npad = (-L) % C
        ids = F.pad(input_ids, (0, npad), value=cfg.pad_id) if npad else input_ids
        x = self.drop(self.tok(ids))                          # [B, Lp, d]

        mem_K = x.new_zeros(B, M, Lyr, H, C, Dh); mem_V = torch.zeros_like(mem_K)
        mem_h = x.new_zeros(B, M, C, cfg.d_model)
        mem_pos = torch.zeros(B, M, dtype=torch.long, device=dev)
        mem_w = x.new_ones(B, M)
        mem_n = 0                                             # filled slots (uniform across batch)
        win: list[dict] = []
        out = []
        trace = []
        select = []                   # recovery: per eviction step (drop-dist d, candidate chunk-starts), differentiable
        evict_logp = x.new_zeros(B)   # GRPO: summed log-prob of sampled evictions

        for k in range(ids.size(1) // C):
            if return_trace:                          # memory chunk-starts read by this chunk (-1 = empty slot)
                ok = (torch.arange(M, device=dev) < mem_n)[None].expand(B, M)
                trace.append(torch.where(ok, mem_pos, torch.full_like(mem_pos, -1)))
            q_pos = torch.arange(k * C, k * C + C, device=dev)
            valid = (torch.arange(M, device=dev) < mem_n).view(1, M, 1).expand(B, M, C).reshape(B, M * C)
            pos_tok = self._mem_positions(mem_pos, mem_n, k)
            w_tok = mem_w[:, :, None].expand(B, M, C).reshape(B, M * C)
            seg = self.seg.view(M, H, Dh)[:, None].expand(M, C, H, Dh).reshape(M * C, H, Dh)
            seg = seg.permute(1, 0, 2)[None].expand(B, H, M * C, Dh)
            mk = mem_K.permute(0, 2, 3, 1, 4, 5).reshape(B, Lyr, H, M * C, Dh)
            mv = mem_V.permute(0, 2, 3, 1, 4, 5).reshape(B, Lyr, H, M * C, Dh)
            if win:
                wk = torch.stack([c["K"] for c in win], dim=3).reshape(B, Lyr, H, len(win) * C, Dh)
                wv = torch.stack([c["V"] for c in win], dim=3).reshape(B, Lyr, H, len(win) * C, Dh)
                wpos = torch.cat([torch.arange(c["pos"], c["pos"] + C, device=dev) for c in win])
            else:
                wk = x.new_zeros(B, Lyr, H, 0, Dh); wv = wk; wpos = torch.zeros(0, device=dev)

            h = x[:, k * C:(k + 1) * C]
            cur = []
            for l in range(Lyr):
                h, kv = self.blocks[l](h, q_pos, mk[:, l], mv[:, l], pos_tok, valid, w_tok, seg, wk[:, l], wv[:, l], wpos)
                cur.append(kv)
            out.append(F.linear(self.norm(h), self.tok.weight))
            win.append({"K": torch.stack([c[0] for c in cur], 1), "V": torch.stack([c[1] for c in cur], 1), "h": h, "pos": k * C})

            if len(win) > w:
                cand = win.pop(0)
                if mem_n < M:
                    mem_K = _set1(mem_K, mem_n, cand["K"]); mem_V = _set1(mem_V, mem_n, cand["V"])
                    mem_h = _set1(mem_h, mem_n, cand["h"])
                    mem_pos = _set1(mem_pos, mem_n, torch.full((B,), cand["pos"], device=dev))
                    mem_n += 1
                else:
                    candpos = torch.full((B, 1), cand["pos"], device=dev)
                    allidx = torch.arange(M + 1, device=dev).expand(B, M + 1)
                    if oracle_keep is not None:                              # oracle: keep needle chunks, bypass the scorer
                        is_needle = (torch.cat([mem_pos, candpos], 1)[:, :, None] == oracle_keep[:, None, :]).any(-1)
                        drop_idx = allidx.float().masked_fill(is_needle, float("inf")).argmin(dim=1)  # drop a non-needle chunk
                        keep = allidx[allidx != drop_idx[:, None]].view(B, M)
                        mem_w = x.new_ones(B, M)                             # plain reads; no scorer/STE gradient into the model
                    elif cfg.evict_mode == "recency":                        # heuristic baseline: drop the oldest chunk (FIFO), no scorer
                        drop_idx = torch.cat([mem_pos, candpos], 1).argmin(dim=1)
                        keep = allidx[allidx != drop_idx[:, None]].view(B, M)
                        mem_w = x.new_ones(B, M)
                    else:
                        win_h = torch.stack([c["h"] for c in win], 1)
                        si = (mem_h.detach(), cand["h"][:, None].detach(), win_h.detach()) if sample_evict \
                            else (mem_h, cand["h"][:, None], win_h)
                        scores = self.scorer(*si)
                        if sample_evict:                                     # GRPO: sample the drop at sample_temp; record log-prob
                            ds = torch.softmax(-scores / self.sample_temp, dim=-1)
                            drop_idx = torch.multinomial(ds, 1).squeeze(1)
                            evict_logp = evict_logp + torch.log(ds.gather(1, drop_idx[:, None]).squeeze(1) + 1e-9)
                            keep = allidx[allidx != drop_idx[:, None]].view(B, M)
                            mem_w = x.new_ones(B, M)                         # plain reads; scorer trained only by the policy gradient
                        else:
                            d = torch.softmax(-scores / cfg.ste_temp, dim=-1)
                            ste = (1 - d) + d.detach()
                            drop_idx = scores.argmin(dim=1)
                            keep = allidx[allidx != drop_idx[:, None]].view(B, M)
                            mem_w = ste.gather(1, keep)
                            if return_select:        # recovery: drop-dist d + the M+1 candidate chunk-starts (pre-eviction)
                                select.append((d, torch.cat([mem_pos, candpos], 1)))
                    mem_K = _gather1(torch.cat([mem_K, cand["K"][:, None]], 1), keep)
                    mem_V = _gather1(torch.cat([mem_V, cand["V"][:, None]], 1), keep)
                    mem_h = _gather1(torch.cat([mem_h, cand["h"][:, None]], 1), keep)
                    mem_pos = torch.cat([mem_pos, candpos], 1).gather(1, keep)

        logits = torch.cat(out, dim=1)[:, :L]
        if return_select:             # recovery: logits + per-step selection (sel_d, sel_ids), each [T, B, M+1]
            if select:
                return logits, torch.stack([s[0] for s in select]), torch.stack([s[1] for s in select])
            return logits, x.new_zeros(0, B, M + 1), torch.zeros(0, B, M + 1, dtype=torch.long, device=dev)
        if sample_evict:
            return (logits, evict_logp, torch.stack(trace)) if return_trace else (logits, evict_logp)
        return (logits, torch.stack(trace)) if return_trace else logits

    @torch.no_grad()
    def mem_trace(self, input_ids: torch.Tensor, oracle_keep: torch.Tensor | None = None) -> torch.Tensor:
        """Per-chunk snapshot of memory chunk-start positions, [n_chunks, B, M] (-1 = empty slot)."""
        return self.forward(input_ids, oracle_keep=oracle_keep, return_trace=True)[1]


def build_ssa_model(*, vocab_size: int, pad_id: int, max_seq_len: int = 1024, n_layers: int = 12,
                    d_model: int = 768, n_heads: int = 12, d_ff: int = 2560, dropout: float = 0.1,
                    rope_theta: float = 10_000.0, chunk_size: int = 16, mem_chunks: int = 64,
                    window_chunks: int = 4, ste_temp: float = 1.0, position_mode: str = "original",
                    evict_mode: str = "learned", **_ignored):
    return SSAModel(SSAConfig(
        vocab_size=vocab_size, pad_id=pad_id, max_seq_len=max_seq_len, n_layers=n_layers,
        d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout, rope_theta=rope_theta,
        chunk_size=chunk_size, mem_chunks=mem_chunks, window_chunks=window_chunks,
        ste_temp=ste_temp, position_mode=position_mode, evict_mode=evict_mode,
    ))
