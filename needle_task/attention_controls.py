"""MKVT attention interventions; the standard SDPA path is unchanged.

NormSoftmax follows Hoffmann et al. (ICML 2024), Eq. 2, with sample standard
deviation as in their reasoning experiment. Statistics use ONLY causal keys.
https://arxiv.org/html/2310.12956v2
"""
import math


def norm_softmax_attention(q, k, v, dropout_p=0.0):
    import torch
    import torch.nn.functional as F
    # Accumulate in fp32 (or fp64 for reference tests). Future keys cannot affect
    # even the normalization denominator. One-key rows use ordinary scaling.
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    scores = q.to(dtype) @ k.to(dtype).transpose(-2, -1)
    count = torch.arange(1, q.size(-2) + 1, device=q.device)[:, None]
    causal = torch.arange(k.size(-2), device=q.device)[None, :] < count
    mean = scores.masked_fill(~causal, 0).sum(-1, keepdim=True) / count
    variance = (scores - mean).masked_fill(~causal, 0).square().sum(-1, keepdim=True)
    variance = variance / (count - 1).clamp_min(1)
    tau = variance.clamp_min(1e-12).sqrt().clamp_max(math.sqrt(q.size(-1)))
    tau = torch.where(count == 1, math.sqrt(q.size(-1)), tau)
    probabilities = (scores / tau).masked_fill(~causal, -torch.inf).softmax(-1)
    return F.dropout(probabilities, dropout_p, training=dropout_p > 0).to(v.dtype) @ v


def attention_state(args, epoch=None):
    mode = getattr(args, 'attention_control', 'standard')
    epoch = getattr(args, 'attention_epoch', 0) if epoch is None else epoch
    warmup = getattr(args, 'attention_warmup_epochs', 15)
    if mode == 'standard' or epoch <= warmup:
        return 'standard', 1.0
    if mode == 'norm_softmax':
        return mode, 1.0
    progress = min(max((epoch - warmup - 1) / (args.epochs - warmup - 1), 0), 1)
    return 'standard', 1 + (args.attention_start_multiplier - 1) * (1 + math.cos(math.pi * progress)) / 2


def configure_attention(model, args, epoch):
    if getattr(args, 'attention_control', 'standard') != 'standard':
        args.attention_epoch = epoch  # Saved with weights, including interrupted/final checkpoints.
        mode, multiplier = attention_state(args)
        for block in model.blocks:
            block.attn.attention_mode = mode
            block.attn.attention_multiplier = multiplier


def validate_attention_control(args, checkpoint=None):
    if args.attention_control != 'standard':
        if args.model_factory != 'needle_task.model:build_model':
            raise ValueError('Attention controls require the dense Transformer factory')
        if args.attention_warmup_epochs < 0 or args.epochs < args.attention_warmup_epochs + 2:
            raise ValueError('Attention controls need at least two epochs after language warmup')
        if not math.isfinite(args.attention_start_multiplier) or args.attention_start_multiplier < 1:
            raise ValueError('Attention start multiplier must be finite and >= 1')
    if checkpoint is not None:
        for key, default in (('attention_control', 'standard'), ('attention_warmup_epochs', 15),
                             ('attention_start_multiplier', 24.0), ('mkvt_paired_queries', False)):
            if getattr(args, key) != checkpoint['args'].get(key, default):
                raise ValueError(f'{key} differs from the checkpoint; use a new run identity')
        if args.attention_control != 'standard' and args.epochs != checkpoint['args']['epochs']:
            raise ValueError('Attention schedule horizon differs from the checkpoint')
