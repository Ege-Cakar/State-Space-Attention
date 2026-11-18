"""Sanity checks for the SSA v0 model: shapes, gradient reaches the scorer, a tiny
overfit on a deterministic pattern (does the STE gradient path actually train?), and
fp64 equivalence of the append-only-store implementation against the archived
copy-per-step reference (ssa_ground_truth.py): logits, traces, selection, gradients."""

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

import needle_task.ssa_ground_truth as gt
from needle_task.ssa import SSAConfig, SSAModel


def tiny():
    # 12 chunks > window(2)+memory(4) so eviction/scoring actually fires.
    cfg = SSAConfig(vocab_size=16, pad_id=0, max_seq_len=64, n_layers=2, d_model=32,
                    n_heads=4, d_ff=64, dropout=0.0, chunk_size=4, mem_chunks=4, window_chunks=2)
    return SSAModel(cfg), cfg


def test_forward_and_grad(mode="original"):
    torch.manual_seed(0)
    model, cfg = tiny()
    object.__setattr__(cfg, "position_mode", mode)
    B, L = 3, 48
    ids = torch.randint(1, cfg.vocab_size, (B, L))
    logits = model(ids)
    assert logits.shape == (B, L, cfg.vocab_size), logits.shape
    (logits.float().log_softmax(-1).mean() * -1).backward()
    params = dict(model.named_parameters())
    for name in ["scorer.head.weight", "scorer.cls", "seg"]:
        g = params[name].grad
        assert g is not None and g.abs().sum() > 0, f"no gradient reached {name}"
    print(f"[{mode}] forward+grad ok, logits {tuple(logits.shape)}")


def test_overfit():
    torch.manual_seed(0)
    model, cfg = tiny()
    B, L = 2, 48
    pat = (torch.arange(L) % (cfg.vocab_size - 2) + 1)        # deterministic -> next-token is learnable
    ids = pat[None].expand(B, L).contiguous()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(200):
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    print(f"overfit loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < 0.3 * losses[0], f"did not overfit: {losses[-1]:.3f}"


def _pair(mode):
    """New-implementation and ground-truth models with identical fp64 weights, plus a batch."""
    torch.manual_seed(0)
    cfg = SSAConfig(vocab_size=16, pad_id=0, max_seq_len=64, n_layers=2, d_model=32,
                    n_heads=4, d_ff=64, dropout=0.0, chunk_size=4, mem_chunks=4, window_chunks=2,
                    position_mode=mode)
    new = SSAModel(cfg).to(torch.float64)
    gt_fields = {f.name for f in dataclasses.fields(gt.SSAConfig)}   # the frozen reference predates
    old = gt.SSAModel(gt.SSAConfig(**{k: v for k, v in cfg.__dict__.items()   # newer decision-side
                                      if k in gt_fields})).to(torch.float64)  # knobs (score_ema, ...)
    old.load_state_dict(new.state_dict())
    ids = torch.randint(1, cfg.vocab_size, (3, 48))
    return new, old, cfg, ids


def test_matches_ground_truth(mode="original"):
    new, old, cfg, ids = _pair(mode)
    tol = dict(atol=1e-12, rtol=1e-10)

    ln, dn, in_ = new(ids, return_select=True)
    lo, do, io = old(ids, return_select=True)
    torch.testing.assert_close(ln, lo, **tol)
    torch.testing.assert_close(dn, do, **tol)
    assert (in_ == io).all(), "selection candidate ids differ"
    torch.testing.assert_close(new(ids, return_trace=True)[1], old(ids, return_trace=True)[1])

    loss = lambda lg: F.cross_entropy(lg[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
    loss(ln).backward(); loss(lo).backward()
    for (n, p), (_, q) in zip(new.named_parameters(), old.named_parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-7, msg=lambda m: f"grad mismatch at {n}: {m}")

    new.zero_grad()                                           # checkpointed grads must match too (STE/seg flow through args)
    loss(new(ids, grad_checkpoint=True)).backward()
    for (n, p), (_, q) in zip(new.named_parameters(), old.named_parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-7, msg=lambda m: f"ckpt grad mismatch at {n}: {m}")

    ok = torch.tensor([[0, 24], [4, -1], [-1, -1]])           # oracle + recency: scorer-free paths
    torch.testing.assert_close(new(ids, oracle_keep=ok), old(ids, oracle_keep=ok), **tol)
    object.__setattr__(new.cfg, "evict_mode", "recency"); object.__setattr__(old.cfg, "evict_mode", "recency")
    torch.testing.assert_close(new(ids), old(ids), **tol)
    object.__setattr__(new.cfg, "evict_mode", "learned"); object.__setattr__(old.cfg, "evict_mode", "learned")

    torch.manual_seed(7); ln, lpn = new(ids, sample_evict=True)   # same RNG call order -> same sampled evictions
    torch.manual_seed(7); lo, lpo = old(ids, sample_evict=True)
    torch.testing.assert_close(ln, lo, **tol)
    torch.testing.assert_close(lpn, lpo, **tol)
    print(f"[{mode}] ground-truth equivalence ok (logits/trace/select/grads/oracle/recency/sampled)")


def test_transformer_ckpt():
    from needle_task.transformer import TransformerConfig, TransformerLM
    torch.manual_seed(0)
    cfg = TransformerConfig(vocab_size=16, max_seq_len=64, n_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    m = TransformerLM(cfg).to(torch.float64)
    ids = torch.randint(1, cfg.vocab_size, (3, 48))
    loss = lambda lg: F.cross_entropy(lg[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
    torch.testing.assert_close(m(ids), m(ids, grad_checkpoint=True), atol=1e-12, rtol=1e-10)
    loss(m(ids)).backward()
    ref = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad()
    loss(m(ids, grad_checkpoint=True)).backward()
    for n, p in m.named_parameters():
        torch.testing.assert_close(p.grad, ref[n], atol=1e-9, rtol=1e-7, msg=lambda msg: f"transformer ckpt grad mismatch at {n}: {msg}")
    print("transformer checkpointing equivalence ok (logits/grads)")


if __name__ == "__main__":
    test_forward_and_grad("original")
    test_forward_and_grad("reindex")
    test_overfit()
    test_matches_ground_truth("original")
    test_matches_ground_truth("reindex")
    test_transformer_ckpt()
    print("all ssa sanity checks passed")
