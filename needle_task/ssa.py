"""State Space Attention (v0) -- append-only-store implementation.

A decoder-LM with no full attention: each layer reads a fixed local window plus a
fixed-capacity memory of past chunks chosen by a learned scorer.

Streaming, per chunk k (window = w chunks, memory = M chunks):
  1. process chunk k, attending to (current memory + window + itself);
  2. push chunk k into the window; the chunk that falls out becomes a candidate;
  3. admit the candidate: if memory has room keep it, else re-score all M+1 and
     drop the argmin (hard top-M via the two-softmax STE).

Memory layout: every chunk's per-layer KV (and final hidden) is a plain graph node
written once (kept even after eviction -- backward needs evicted chunks, they were
read while alive); membership is a [B, M] tensor of chunk positions and "evict" just
drops an index. Per-example batched reads go through a detached append-only store
plus `_ReadRows`, whose backward routes read-gradients to the producing chunk
tensors without ever saving store values (no autograd version chains, no per-step
bank copies). Retained training memory is the O(L) chunk store plus each read's
(M+w+1)-chunk working set (the matmul-saved keys -- removable only by recompute);
the bit-identical copy-per-step formulation is archived in ssa_ground_truth.py. At
inference the same loop runs under no_grad (a deployment cache would keep only the
M live store rows).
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
    seg_bias: bool = True           # learned q·seg[slot] bias on memory keys; False = ablate (the
                                    # bias is the ONE learned read-path term a transformer lacks —
                                    # suspect for suppressing multi-hop circuit formation, 2026-07-31)
    evict_mode: str = "learned"     # "learned" (scorer) | "recency" (drop-oldest heuristic baseline, no scorer)
    evict_delay: int = 0            # K (--evict-delay): a dropped chunk stays READABLE for K more
                                    # chunk steps before deletion; the scored live capacity shrinks
                                    # to M-K so total readable stays <= M (budget-honest; after
                                    # DMS, arXiv:2506.05345). PARALLEL
                                    # substrate only — this sequential module ignores it, and
                                    # token_train's validate_args guards the untested combinations.
    score_ema: float = 0.0          # beta: evict on an EMA of scores over eviction rounds (0 = raw scores).
                                    # Decisions use the smoothed value; STE/credit gradients stay on the raw
                                    # scores (the surrogate mismatch is the same kind STE already accepts).
    score_norm: bool = False        # --score-norm: standardize every produced slate (ssa_parallel.
                                    # standardize_scores) so argmin is unchanged but the softmax consumers'
                                    # effective temperature stops drifting with ||s||.
    kv_dtype: str = "float32"       # K/V STORAGE precision at the projection boundary: "float32" |
                                    # "bfloat16" (equal-bytes memory matching against
                                    # BF16 native caches). Rounding happens once, right after the qkv
                                    # projection, in training and in the streaming cache alike; rope,
                                    # attention math, residual and scorer stay FP32.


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
        if cfg.kv_dtype not in ("float32", "bfloat16"):
            raise ValueError("kv_dtype must be float32 or bfloat16")
        self.kv_dtype = cfg.kv_dtype
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def storage(self, *tensors):
        """Round K/V to the configured storage precision; gradients pass straight through."""
        if self.kv_dtype == "float32":
            return tensors
        return tuple(t.to(torch.bfloat16).to(t.dtype) for t in tensors)

    def forward(self, x, q_pos, mem_k, mem_v, mem_pos, mem_valid, mem_w, mem_seg, win_k, win_v, win_pos):
        B, C, d = x.shape
        H, Dh = self.h, self.dh
        dt = x.dtype
        q, k_self, v_self = self.qkv(x).view(B, C, 3, H, Dh).permute(2, 0, 3, 1, 4)  # each [B,H,C,Dh]
        k_self, v_self = self.storage(k_self, v_self)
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

    def forward_queries(self, qx, kvx):
        """Attention outputs for a query prefix only; exact when later token outputs are dead."""
        B, Nq, d = qx.shape
        q = F.linear(qx, self.qkv.weight[:d])
        k, v = F.linear(kvx, self.qkv.weight[d:]).chunk(2, -1)
        q = q.view(B, Nq, self.h, self.dh).transpose(1, 2)
        k, v = (t.view(B, -1, self.h, self.dh).transpose(1, 2) for t in (k, v))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, Nq, d))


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
        cls = x[:, :ns]
        cls = cls + self.attn.forward_queries(self.n1(cls), self.n1(x))
        cls = cls + self.ffn(self.n2(cls))
        return self.head(cls).squeeze(-1)                     # [B,M+1]


class _ReadRows(torch.autograd.Function):
    """Batched per-example gather from a detached append-only store, with gradients
    routed to the per-chunk producer tensors. Backward saves only `flat` (row =
    b*T + chunk id), never store values, so the store's later in-place writes are
    invisible to autograd (no version chains, no per-step bank copies)."""

    @staticmethod
    def forward(ctx, store_flat, flat, chunk_ids, *chunks):
        ctx.ids, ctx.n = chunk_ids, len(chunks)             # chunk_ids [B, rows]: which chunk each row read
        ctx.set_materialize_grads(False)
        return store_flat.index_select(0, flat)

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return (None,) * (3 + ctx.n)
        (B, rows), n = ctx.ids.shape, ctx.n
        flat2 = (torch.arange(B, device=ctx.ids.device)[:, None] * n + ctx.ids).reshape(-1)
        buf = grad.new_zeros((B * n,) + grad.shape[1:])
        buf.index_add_(0, flat2, grad)
        buf = buf.view(B, n, *grad.shape[1:])
        hit = torch.bincount(ctx.ids.reshape(-1), minlength=n).cpu()   # one sync, not one per chunk
        return (None, None, None) + tuple(buf[:, j] if hit[j] else None for j in range(n))


class SSABackbone(nn.Module):
    """Shared reader layers; each SSA factory owns its scorer and initialization order."""
    def __init__(self, cfg: SSAConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(SSABlock(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.seg = nn.Parameter(torch.zeros(cfg.mem_chunks, cfg.d_model))  # memory key segment emb
        self.sample_temp = 1.0   # GRPO eviction-sampling temperature (set by the trainer; higher = more divergence)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)


class SSAModel(SSABackbone):
    """Legacy sequential SSA with its hidden-state scorer."""

    def __init__(self, cfg: SSAConfig):
        super().__init__(cfg)
        self.scorer = Scorer(cfg)
        self.apply(self._init)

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

    def forward(self, input_ids: torch.Tensor, oracle_keep: torch.Tensor | None = None, sample_evict: bool = False, return_trace: bool = False, return_select: bool = False, grad_checkpoint: bool = False):
        cfg = self.cfg
        B, L = input_ids.shape
        C, H, Lyr, M, w = cfg.chunk_size, cfg.n_heads, cfg.n_layers, cfg.mem_chunks, cfg.window_chunks
        Dh, dev = cfg.d_model // H, input_ids.device
        assert not grad_checkpoint or cfg.dropout == 0, "grad_checkpoint recompute requires dropout 0"
        npad = (-L) % C
        ids = F.pad(input_ids, (0, npad), value=cfg.pad_id) if npad else input_ids
        x = self.drop(self.tok(ids))                          # [B, Lp, d]
        T = ids.size(1) // C

        # append-only chunk stores: the lists hold each chunk's KV/hidden exactly once
        # as ordinary graph nodes (evicted chunks included -- backward needs them); the
        # detached tensors mirror the same values for batched per-example reads via
        # _ReadRows. Eviction drops an index from mem_pos; values stay.
        ks_list = [[] for _ in range(Lyr)]
        vs_list = [[] for _ in range(Lyr)]
        hs_list = []
        dks = [x.new_zeros(B, T, H, C, Dh) for _ in range(Lyr)]
        dvs = [x.new_zeros(B, T, H, C, Dh) for _ in range(Lyr)]
        dhs = x.new_zeros(B, T, C, cfg.d_model)

        mem_pos = torch.zeros(B, M, dtype=torch.long, device=dev)  # chunk-start positions, slot order
        mem_w = x.new_ones(B, M)                              # STE weights gating the next read
        mem_n = 0                                             # filled slots (uniform across batch)
        allidx = torch.arange(M + 1, device=dev).expand(B, M + 1)
        seg = self.seg.view(M, H, Dh)[:, None].expand(M, C, H, Dh).reshape(M * C, H, Dh)
        seg = seg.permute(1, 0, 2)[None].expand(B, H, M * C, Dh)
        brow = torch.arange(B, device=dev)[:, None] * T       # store row offset per example
        out = []
        trace = []
        select = []                   # recovery: per eviction step (drop-dist d, candidate chunk-starts), differentiable
        evict_logp = x.new_zeros(B)   # GRPO: summed log-prob of sampled evictions
        ema_s = None                  # score_ema: smoothed resident scores [B, M], detached (decisions only)

        for k in range(T):
            if return_trace:                          # memory chunk-starts read by this chunk (-1 = empty slot)
                ok = (torch.arange(M, device=dev) < mem_n)[None].expand(B, M)
                trace.append(torch.where(ok, mem_pos, torch.full_like(mem_pos, -1)))
            q_pos = torch.arange(k * C, k * C + C, device=dev)
            valid = (torch.arange(M, device=dev) < mem_n).view(1, M, 1).expand(B, M, C).reshape(B, M * C)
            pos_tok = self._mem_positions(mem_pos, mem_n, k)
            w_tok = mem_w[:, :, None].expand(B, M, C).reshape(B, M * C)
            cid = mem_pos // C                                # residents' chunk ids (unfilled slots masked by `valid`)
            flat = (brow + cid).reshape(-1)                   # ...as store rows
            wn = min(k, w)
            wpos = torch.arange((k - wn) * C, k * C, device=dev)

            h = x[:, k * C:(k + 1) * C]
            for l in range(Lyr):
                # grad-carrying tensors (h, STE weights, seg, chunk KV) must be checkpoint
                # ARGS -- closure-captured tensors are constants to checkpoint recompute.
                def step(h_in, wt, sg, *chunks, l=l, k=k, wn=wn, flat=flat, cid=cid,
                         q_pos=q_pos, pos_tok=pos_tok, valid=valid, wpos=wpos):
                    nc = len(chunks) // 2
                    mk = _ReadRows.apply(dks[l].view(B * T, H, C, Dh), flat, cid, *chunks[:nc])
                    mv = _ReadRows.apply(dvs[l].view(B * T, H, C, Dh), flat, cid, *chunks[nc:])
                    h_out, (ksf, vsf) = self.blocks[l](
                        h_in, q_pos,
                        mk.view(B, M, H, C, Dh).permute(0, 2, 1, 3, 4).reshape(B, H, M * C, Dh),
                        mv.view(B, M, H, C, Dh).permute(0, 2, 1, 3, 4).reshape(B, H, M * C, Dh),
                        pos_tok, valid, wt, sg,
                        torch.cat(chunks[k - wn:k], dim=2) if wn else x.new_zeros(B, H, 0, Dh),
                        torch.cat(chunks[nc + k - wn:nc + k], dim=2) if wn else x.new_zeros(B, H, 0, Dh),
                        wpos)                                 # window chunk ids are batch-uniform: read the lists directly
                    return h_out, ksf, vsf
                if grad_checkpoint:                           # recompute reads+block in backward: retained memory
                    h, k_self, v_self = torch.utils.checkpoint.checkpoint(   # drops to the O(L) chunk store
                        step, h, w_tok, seg, *ks_list[l], *vs_list[l], use_reentrant=False)
                else:
                    h, k_self, v_self = step(h, w_tok, seg, *ks_list[l], *vs_list[l])
                ks_list[l].append(k_self); dks[l][:, k] = k_self.detach()
                vs_list[l].append(v_self); dvs[l][:, k] = v_self.detach()
            hs_list.append(h); dhs[:, k] = h.detach()
            out.append(F.linear(self.norm(h), self.tok.weight))

            if k >= w:                                        # chunk k-w exits the window: admit or evict
                cpos = (k - w) * C
                if mem_n < M:
                    mem_pos = mem_pos.clone()
                    mem_pos[:, mem_n] = cpos
                    mem_n += 1
                    continue
                candpos = torch.full((B, 1), cpos, device=dev)
                ste = None
                if oracle_keep is not None:                              # oracle: keep needle chunks, bypass the scorer
                    is_needle = (torch.cat([mem_pos, candpos], 1)[:, :, None] == oracle_keep[:, None, :]).any(-1)
                    drop_idx = allidx.float().masked_fill(is_needle, float("inf")).argmin(dim=1)  # drop a non-needle chunk
                elif cfg.evict_mode == "recency":                        # heuristic baseline: drop the oldest chunk (FIFO), no scorer
                    drop_idx = torch.cat([mem_pos, candpos], 1).argmin(dim=1)
                else:
                    def score(*hchunks, flat=flat, cid=cid, c=cpos // C, k=k):
                        res_h = _ReadRows.apply(dhs.view(B * T, C, -1), flat, cid, *hchunks).view(B, M, C, -1)
                        si = (res_h, hchunks[c][:, None], torch.stack(hchunks[k - w + 1:k + 1], dim=1))
                        if sample_evict:
                            si = tuple(t.detach() for t in si)
                        return self.scorer(*si)
                    if grad_checkpoint and not sample_evict:  # the scorer subgraph is ~most of a step's activations
                        scores = torch.utils.checkpoint.checkpoint(score, *hs_list, use_reentrant=False)
                    else:
                        scores = score(*hs_list)
                    if sample_evict:                                     # GRPO: sample the drop at sample_temp; record log-prob
                        ds = torch.softmax(-scores / self.sample_temp, dim=-1)
                        drop_idx = torch.multinomial(ds, 1).squeeze(1)
                        evict_logp = evict_logp + torch.log(ds.gather(1, drop_idx[:, None]).squeeze(1) + 1e-9)
                    else:
                        d = torch.softmax(-scores / cfg.ste_temp, dim=-1)
                        ste = (1 - d) + d.detach()
                        if cfg.score_ema:         # evict on the EMA over rounds; survivors carry their state
                            prev = scores[:, :M].detach() if ema_s is None else ema_s
                            sm = torch.cat([cfg.score_ema * prev + (1 - cfg.score_ema) * scores[:, :M].detach(),
                                            scores[:, M:].detach()], 1)
                            drop_idx = sm.argmin(dim=1)
                        else:
                            drop_idx = scores.argmin(dim=1)
                        if return_select:        # recovery: drop-dist d + the M+1 candidate chunk-starts (pre-eviction)
                            select.append((d, torch.cat([mem_pos, candpos], 1)))
                keep = allidx[allidx != drop_idx[:, None]].view(B, M)
                if cfg.score_ema and ste is not None:
                    ema_s = sm.gather(1, keep)
                mem_w = ste.gather(1, keep) if ste is not None else x.new_ones(B, M)  # plain reads unless learned-STE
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
                    evict_mode: str = "learned", score_ema: float = 0.0, score_norm: bool = False,
                    seg_bias: bool = True, evict_delay: int = 0, kv_dtype: str = "float32", **_ignored):
    return SSAModel(SSAConfig(
        vocab_size=vocab_size, pad_id=pad_id, max_seq_len=max_seq_len, n_layers=n_layers,
        d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout, rope_theta=rope_theta,
        chunk_size=chunk_size, mem_chunks=mem_chunks, window_chunks=window_chunks,
        ste_temp=ste_temp, position_mode=position_mode, evict_mode=evict_mode, score_ema=score_ema,
        score_norm=score_norm, seg_bias=seg_bias, evict_delay=evict_delay, kv_dtype=kv_dtype))
