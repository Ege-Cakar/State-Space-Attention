"""Learned KV eviction on the Transformer reader: DCP and DMS.

DCP, Dynamic Context Pruning (Anagnostidis et al., NeurIPS 2023, arXiv 2305.15805, Sec. 3 and App. A-B).
  Per layer: interaction projections W_qint, W_kint (d x r, He init) on the attention's normalized input and a
  scalar beta (init 2). x[n, j] = q_int_n . k_int_j / sqrt(r) + beta. Query k sees key j with weight
  I[k, j] = prod_{n=j+1..k} sigma_alpha(x[n, j]) (I[k, k] = 1); log I is added to every head's scores, so one
  keep/drop decision per layer is shared by the heads and a drop is permanent. sigma_alpha is the alpha-sigmoid
  argmax_p p x + H_alpha(p) (Tsallis entropy), alpha raised 1 -> alpha_max by a cosine schedule; evaluation uses
  the step function (keep j while every x[n, j] > 0). Loss term: gamma * mean of I over a row's valid pairs
  j < k and over layers.
DMS, Dynamic Memory Sparsification (Lancucki et al., NeurIPS 2025, arXiv 2506.05345, Sec. 3; official code
  NVIDIA/Model-Optimizer@9dc9221 experimental/dms, followed where the paper is silent).
  Per layer and head: logit_t = scale * Linear(RMSNorm(residual_t)) - offset, Linear zero-init. Training:
  z = (logit + logistic noise) / tau, p = sigmoid(z); key j's score gets log(1 - p_{j+1}) for queries more than
  `window` positions later (the decision about token j is made at j + 1). The hard decision p > 0.5 with a
  straight-through gradient, averaged over heads, valid positions and layers, is the evicted fraction that the
  one-sided loss max(target - fraction, 0) pulls up. Evaluation: key j is dropped once q - j > window if
  logit_{j+1} > 0.
Training (model.train()) uses the soft masks; eval mode uses the hard rules with no cap. The capped streaming
decoder used for the reported numbers is needle_task.slm.kv_learned_eviction.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .transformer import RMSNorm, TransformerConfig, TransformerLM, rotate_half

FIELDS = {'dcp': ('rank', 'beta_init', 'alpha_max', 'alpha_updates', 'gamma'),
          'dms': ('window', 'tau', 'logit_scale', 'logit_offset', 'final_cr', 'cr_updates')}
ARCHITECTURES = {'transformer_dcp': 'dcp', 'transformer_dms': 'dms'}
LOG_FLOOR = 1e-30          # log of an exactly-zero alpha-sigmoid (alpha > 1 saturates): finite, gradient-free


def validate(method, cfg, reader):
    if method not in FIELDS or not isinstance(cfg, dict) or set(cfg) != set(FIELDS[method]):
        raise ValueError(f'{method} eviction needs exactly the fields {FIELDS[method]}')
    if (reader.get('attention_window', 0) or reader['attention_mode'] != 'standard'
            or reader['attention_multiplier'] != 1 or reader['input_conv_width']):
        raise ValueError('Learned eviction applies to the full-attention standard Transformer')
    if method == 'dcp':
        if (type(cfg['rank']) is not int or cfg['rank'] < 1 or cfg['alpha_max'] <= 1 or cfg['gamma'] < 0
                or type(cfg['alpha_updates']) is not int or cfg['alpha_updates'] < 1):
            raise ValueError('Invalid DCP settings')
    elif (type(cfg['window']) is not int or cfg['window'] < 0 or cfg['tau'] <= 0 or cfg['final_cr'] < 1
          or type(cfg['cr_updates']) is not int or cfg['cr_updates'] < 1):
        raise ValueError('Invalid DMS settings')


def dcp_alpha(cfg, update):
    """Cosine 1 -> alpha_max over alpha_updates cumulative updates, then held (paper Fig. 3 left)."""
    t = min(update / cfg['alpha_updates'], 1.)
    return 1 + (cfg['alpha_max'] - 1) * (1 - math.cos(math.pi * t)) / 2


def dms_target(cfg, update):
    """Fraction to evict: CR linear 1 -> final_cr over cr_updates, then held (official dms_schedule)."""
    cr = 1 + (cfg['final_cr'] - 1) * min(update / cfg['cr_updates'], 1.)
    return 1 - 1 / cr


def _bisect(x, a, iters: int = 30):
    lo, hi = torch.zeros_like(x), torch.ones_like(x)
    for _ in range(iters):                      # f(p) = (p^a - (1-p)^a) / a increases from -1/a to 1/a
        mid = (lo + hi) * .5
        below = mid.pow(a) - (1 - mid).pow(a) < a * x
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return torch.where(a * x <= -1, 0., torch.where(a * x >= 1, 1., (lo + hi) * .5))   # exact where saturated


_bisect_cuda = torch.compile(_bisect, dynamic=True)


class AlphaSigmoid(torch.autograd.Function):
    """sigma_alpha(x) = argmax_{p in [0,1]} p x + H_alpha(p): x = (p^a - (1-p)^a)/a with a = alpha - 1, saturating at
    +-1/a; alpha = 1 is the logistic sigmoid. Gradient by the implicit function: dp/dx = 1/(p^(a-1) + (1-p)^(a-1))
    inside (0, 1), zero where saturated."""

    @staticmethod
    def forward(ctx, x, alpha):
        a = float(alpha) - 1
        if a < 0:
            raise ValueError('alpha-sigmoid needs alpha >= 1')
        with torch.no_grad():
            x = x.float()
            p = torch.sigmoid(x) if a == 0 else (_bisect_cuda if x.is_cuda else _bisect)(x, x.new_tensor(a))
        ctx.save_for_backward(p); ctx.a = a
        return p

    @staticmethod
    def backward(ctx, grad):
        p, = ctx.saved_tensors; a = ctx.a
        inside = (p > 0) & (p < 1)
        safe = p.clamp(1e-30, 1 - 1e-7)
        slope = 1 / (safe.pow(a - 1) + (1 - safe).pow(a - 1))
        return torch.where(inside, grad * slope, 0.), None


def alpha_sigmoid(x, alpha):
    return AlphaSigmoid.apply(x, alpha)


class DCPGate(nn.Module):
    def __init__(self, d_model, rank, beta_init):
        super().__init__()
        self.q, self.k = nn.Linear(d_model, rank, bias=False), nn.Linear(d_model, rank, bias=False)
        for layer in (self.q, self.k):
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')     # 'He' init (paper Fig. 3)
        self.interaction_bias = nn.Parameter(torch.tensor(float(beta_init)))
        self.rank = rank

    def logits(self, h):
        """x[b, n, j] from the attention's normalized input h [B, L, d], in fp32 (autocast off): the sign of x
        decides a permanent drop and log I sums thousands of terms."""
        with torch.autocast(h.device.type, enabled=False):
            h = h.float()
            q, k = F.linear(h, self.q.weight.float()), F.linear(h, self.k.weight.float())
            return q @ k.transpose(-1, -2) / math.sqrt(self.rank) + self.interaction_bias.float()


class DMSGate(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, heads, bias=False)
        nn.init.zeros_(self.proj.weight)

    def logits(self, residual, scale, offset):
        """Eviction logits [B, H, L] in fp32 from the residual stream before the attention norm."""
        return (scale * self.proj(self.norm(residual)).float() - offset).transpose(1, 2)


def _tril(L, device, diagonal=0):
    return torch.ones(L, L, dtype=torch.bool, device=device).tril(diagonal)


def dcp_soft(x, alpha):
    """Training bias log I [B, L, L] (query, key); -inf above the diagonal, 0 on it."""
    L = x.size(-1); lower = _tril(L, x.device, -1)
    logp = alpha_sigmoid(x, alpha).clamp_min(LOG_FLOOR).log().masked_fill(~lower, 0.)
    return logp.cumsum(-2).masked_fill(~_tril(L, x.device), float('-inf'))


def dcp_hard(x):
    """Step-function keep mask [B, L, L]: j visible to k iff j <= k and x[n, j] > 0 for every n in (j, k]."""
    L = x.size(-1)
    dropped = ((x <= 0) & _tril(L, x.device, -1)).cumsum(-2) > 0
    return ~dropped & _tril(L, x.device)


def dms_shift(values, fill):
    """The decision about key j comes from position j + 1 (the official code pads the last key, which no query
    can evict)."""
    return F.pad(values[..., 1:], (0, 1), value=fill)


def dms_soft(z, window):
    """Training bias [B, H, L, L] from z = (logit + noise) / tau: log(1 - sigmoid(z_{j+1})) for q - j > window."""
    far = _tril(z.size(-1), z.device, -window - 1)                      # q - j > window
    return torch.where(far, dms_shift(F.logsigmoid(-z), math.log(.5))[:, :, None, :], 0.)


def dms_hard(logits, window):
    """Evaluation keep mask [B, H, L, L]: j visible to q iff j <= q and (q - j <= window or logit_{j+1} <= 0)."""
    L = logits.size(-1)
    evicted = dms_shift((logits > 0).float(), 0.)[:, :, None, :] > 0
    return _tril(L, logits.device) & ~(evicted & _tril(L, logits.device, -window - 1))


def dms_straight_through(z):
    """Hard decision p > 0.5 forward, sigmoid gradient backward (official get_gating_with_noise)."""
    p = torch.sigmoid(z)
    return (p > .5).to(p.dtype) - p.detach() + p


class LearnedEvictionLM(TransformerLM):
    """TransformerLM plus one DCP or DMS gate per block. forward(..., valid=mask) records per-row statistics in
    self.eviction_stats (tensors with gradient where the loss uses them)."""

    def __init__(self, cfg: TransformerConfig, method, eviction):
        super().__init__(cfg)
        self.method, self.eviction = method, dict(eviction)
        for block in self.blocks:
            block.eviction = (DCPGate(cfg.d_model, eviction['rank'], eviction['beta_init']) if method == 'dcp'
                              else DMSGate(cfg.d_model, cfg.n_heads))
        self.update = 0          # cumulative post-training update index (schedules); the trainer sets it every update
        self.eviction_stats = None

    def set_update(self, update):
        self.update = update

    def _block(self, block, x, valid):
        a = block.attn; h = block.attn_norm(x); B, L, _ = h.shape
        q, k, v = a.qkv(h).view(B, L, 3, a.n_heads, a.head_dim).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        cos, sin = a.rope(L, x.device, q.dtype)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        neg = float('-inf')
        if self.method == 'dcp':
            logits = block.eviction.logits(h)
            if self.training:
                bias = dcp_soft(logits, dcp_alpha(self.eviction, self.update))
                pairs = valid[:, :, None] & valid[:, None, :] & _tril(L, x.device, -1)
                stat = (bias.exp() * pairs).sum((1, 2))                        # sum of I over valid pairs j < k
            else:
                bias, stat = torch.zeros_like(logits).masked_fill(~dcp_hard(logits), neg), None
            bias = bias[:, None]
        else:
            e = self.eviction; logits = block.eviction.logits(x, e['logit_scale'], e['logit_offset'])
            if self.training:
                u = torch.rand_like(logits).clamp(1e-20, 1 - 1e-7)
                z = (logits + u.log() - (-u).log1p()) / e['tau']             # logistic = difference of two Gumbels
                bias = dms_soft(z, e['window']).masked_fill(~_tril(L, x.device), neg)
                stat = (dms_straight_through(z) * valid[:, None]).sum((1, 2))   # evicted decisions, valid positions
            else:
                bias = torch.zeros(B, a.n_heads, L, L, device=x.device).masked_fill(~dms_hard(logits, e['window']), neg)
                stat = None
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                           dropout_p=a.drop.p if self.training else 0.)
        x = x + a.out(y.transpose(1, 2).contiguous().view(B, L, -1))
        x = x + block.ffn(block.ffn_norm(x))
        return x, (stat if stat is not None else x.new_zeros(B))

    def forward(self, input_ids, grad_checkpoint=False, return_hidden=False, valid=None):
        if input_ids.size(1) > self.cfg.max_seq_len:
            raise ValueError(f'sequence length {input_ids.size(1)} exceeds max_seq_len={self.cfg.max_seq_len}')
        valid = torch.ones_like(input_ids, dtype=torch.bool) if valid is None else valid.bool()
        x = self.drop(self.tok_emb(input_ids)); total = 0
        for block in self.blocks:
            if grad_checkpoint and torch.is_grad_enabled():      # RNG state is replayed: same noise and dropout
                x, stat = torch.utils.checkpoint.checkpoint(self._block, block, x, valid, use_reentrant=False)
            else:
                x, stat = self._block(block, x, valid)
            total = total + stat
        n = valid.sum(1).float()
        count = n * (n - 1) / 2 if self.method == 'dcp' else n * self.cfg.n_heads
        self.eviction_stats = dict(fraction=total / (count.clamp_min(1) * len(self.blocks)), rows=valid.any(1)) \
            if self.training else None
        hidden = self.norm(x)
        logits = F.linear(hidden, self.tok_emb.weight)
        return (logits, hidden) if return_hidden else logits


def penalty(model, update):
    """Per-row eviction loss terms [B] of the last training forward: DCP gamma * mean I, DMS max(target - evicted
    fraction, 0). Returns (terms, logged scalars)."""
    s = model.eviction_stats; e = model.eviction
    if s is None:
        raise RuntimeError('No training forward recorded eviction statistics')
    if model.method == 'dcp':
        terms = e['gamma'] * s['fraction']
        logged = dict(alpha=dcp_alpha(e, update), mean_keep=float(s['fraction'].detach().mean()))
    else:
        target = dms_target(e, update)
        terms = (target - s['fraction']).clamp_min(0)
        logged = dict(target_evicted=target, evicted=float(s['fraction'].detach().mean()))
    return terms * s['rows'], logged
