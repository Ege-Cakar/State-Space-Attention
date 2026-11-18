"""Exactness checks for the GDN state path: the chunked UT-transform scan against a per-token
transcription of the paper recurrence (o, u, logits, gradients, fp64), grad-checkpoint
bit-exactness, brute-force top-w cache membership, and a tiny overfit smoke."""

import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

import needle_task.gdn as gdn
from needle_task.gdn import GDNConfig, GDNModel, build_gdn_model, cache_membership

FWD = dict(atol=1e-12, rtol=1e-10)
GRAD = dict(atol=1e-9, rtol=1e-7)


def tiny(**over):
    # gdn_chunk 8 with T=49 is a deliberate non-multiple (pad rows must be exact state no-ops).
    base = dict(vocab_size=16, pad_id=0, max_seq_len=64, n_layers=2, d_model=32, n_heads=4,
                d_ff=64, dropout=0.0, gdn_chunk=8, gdn_block=4, cache_w=4, evict="none")
    return GDNConfig(**(base | over))


def naive_scan(q, k, v, log_alpha, beta, chunk=None):
    """The paper recurrence verbatim, per token: e = v - a S^T k; u = b e; S = a S + k u^T; o = S^T q."""
    B, H, T, dh = v.shape
    a = log_alpha.exp()
    S = v.new_zeros(B, H, dh, dh)
    o, u = [], []
    for t in range(T):
        at, bt = a[:, :, t, None, None], beta[:, :, t, None, None]
        qt, kt, vt = (z[:, :, t, :, None] for z in (q, k, v))
        ut = bt * (vt - at * (S.transpose(-1, -2) @ kt))
        S = at * S + kt @ ut.transpose(-1, -2)                      # o is read post-update
        o.append((S.transpose(-1, -2) @ qt)[..., 0])
        u.append(ut[..., 0])
    return torch.stack(o, 2), torch.stack(u, 2)


def _batch(cfg, B=3, T=49, pad_from=40):
    ids = torch.randint(1, cfg.vocab_size, (B, T))
    ids[-1, pad_from:] = cfg.pad_id                                # trailing pads: beta = log_alpha = 0
    return ids


def _loss(logits, ids):
    V = logits.size(-1)
    return F.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1))


def test_chunked_matches_naive():
    torch.manual_seed(0)
    cfg = tiny()
    model = GDNModel(cfg).to(torch.float64)
    ids = _batch(cfg)

    block = model.blocks[0]                                        # scan level: the model's own projections
    pre = block.attn.project(block.attn_norm(model.tok_emb(ids)), ids != cfg.pad_id)
    ref_o, ref_u = naive_scan(*pre)
    for c in (4, 8):
        o, u = gdn.gdn_chunk_scan(*pre, c)
        torch.testing.assert_close(o, ref_o, **FWD, msg=lambda m, c=c: f"o mismatch at chunk {c}: {m}")
        torch.testing.assert_close(u, ref_u, **FWD, msg=lambda m, c=c: f"u mismatch at chunk {c}: {m}")

    logits = model(ids)                                            # model level: swap in the naive scan
    _loss(logits, ids).backward()
    ref = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()
    chunked = gdn.gdn_chunk_scan
    gdn.gdn_chunk_scan = naive_scan
    try:
        naive_logits = model(ids)
        _loss(naive_logits, ids).backward()
    finally:
        gdn.gdn_chunk_scan = chunked
    torch.testing.assert_close(logits, naive_logits, **FWD)
    for n, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"no gradient reached {n}"
        torch.testing.assert_close(p.grad, ref[n], **GRAD, msg=lambda m, n=n: f"grad mismatch at {n}: {m}")
    print(f"chunked scan == naive recurrence (o/u at c in 4,8; logits/{len(ref)} param grads) ok")


def test_grad_checkpoint_bitexact():
    for evict in ("none", "betae"):                                 # betae: membership must rebuild on recompute
        torch.manual_seed(0)
        cfg = tiny(evict=evict)
        model = GDNModel(cfg).to(torch.float64)
        ids = _batch(cfg)
        plain = model(ids)
        _loss(plain, ids).backward()
        ref = {n: p.grad.clone() for n, p in model.named_parameters()}
        model.zero_grad()
        ckpt = model(ids, grad_checkpoint=True)
        _loss(ckpt, ids).backward()
        assert (plain == ckpt).all(), f"[{evict}] checkpointed logits differ"
        for n, p in model.named_parameters():
            assert (p.grad == ref[n]).all(), f"[{evict}] checkpointed grad differs at {n}"
    print("grad-checkpoint bit-exact for evict none/betae (logits + all param grads) ok")


def test_topw_membership_matches_bruteforce():
    torch.manual_seed(0)
    B, T, block, w = 3, 23, 4, 5                                   # boundary 1 has 4 < w candidates
    m = torch.randn(B, T)
    m[0, 3] = m[2, 7] = float("-inf")
    valid = torch.ones(B, T, dtype=torch.bool)
    valid[1, 18:] = False
    mem = cache_membership(m, block, w, valid)
    nb = -(-T // block)
    assert mem.shape == (B, nb, w), mem.shape
    assert (mem[:, 0] == -1).all(), "block 0 must be empty"
    for b in range(B):
        banned = {j for j in range(T) if not valid[b, j] or m[b, j] == float("-inf")}
        assert not (banned & set(mem[b].flatten().tolist())), f"-inf/pad admitted at row {b}"
        for c in range(1, nb):
            cand = [j for j in range(c * block) if j not in banned]
            want = sorted(cand, key=lambda j: -m[b, j])[:w]
            got = mem[b, c].tolist()
            assert got == want + [-1] * (w - len(want)), (b, c, got, want)
    print(f"top-w membership == brute force ({B}x{nb} boundaries, block 0 empty, -1 padding) ok")


def test_score_fixed_at_write():
    torch.manual_seed(0)
    cfg = tiny(evict="betae")
    model = GDNModel(cfg).to(torch.float64)
    ids = _batch(cfg, pad_from=49)                                  # prefix invariance is a no-pad property
    full = model(ids, return_stats=True)[1]
    assert not any(s["m"].requires_grad for s in full), "surprise must not carry gradient"
    for t in (8, 17, 40):
        pre = model(ids[:, :t], return_stats=True)[1]
        for l, (a, b) in enumerate(zip(full, pre)):
            torch.testing.assert_close(a["m"][:, :t], b["m"], **FWD,
                                       msg=lambda msg, l=l, t=t: f"m drifted at layer {l}, t={t}: {msg}")
    print("surprise fixed at write (prefix-invariant m at t in 8,17,40; requires_grad False) ok")


def test_gate_off_equals_pure_gdn():
    torch.manual_seed(0)
    hola = GDNModel(tiny(evict="betae")).to(torch.float64)
    gates = torch.cat([torch.sigmoid(b.attn.cache_gate) for b in hola.blocks])
    assert gates.max() < 0.02, f"fresh gate too open: {gates.max():.4f}"
    pure = GDNModel(tiny(evict="none")).to(torch.float64)
    keep = set(pure.state_dict())
    pure.load_state_dict({k: v for k, v in hola.state_dict().items() if k in keep})
    ids = _batch(tiny())
    open_gate = hola(ids)
    with torch.no_grad():
        for b in hola.blocks:
            b.attn.cache_gate.fill_(-1e9)                            # sigmoid == 0 exactly in fp64
    a, b = hola(ids), pure(ids)
    assert (a == b).all(), f"gate-off differs from pure GDN by {(a - b).abs().max():.3e}"
    moved = (open_gate - b).abs().max()                               # the read must not be a no-op
    assert moved > 1e-4, f"cache read has no effect at the fresh gate: {moved:.3e}"
    print(f"gate off == pure GDN bit-exactly; fresh gate {gates.max():.4f} < 0.02 moves logits {moved:.2e} ok")


def test_recency_variant_is_fifo():
    torch.manual_seed(0)
    cfg = tiny(evict="recency")
    model = GDNModel(cfg)
    ids = _batch(cfg)
    mem = model(ids, return_stats=True)[1][0]["members"]
    blk, w, T = cfg.gdn_block, cfg.cache_w, ids.size(1)
    for i in range(ids.size(0)):
        live = [j for j in range(T) if ids[i, j] != cfg.pad_id]
        for b in range(mem.size(1)):
            want = [j for j in live if j < b * blk][-w:][::-1]       # most recent first
            assert mem[i, b].tolist() == want + [-1] * (w - len(want)), (i, b, mem[i, b].tolist(), want)
    print(f"recency membership is FIFO (last {w} valid tokens of earlier blocks) ok")


def test_score_variants():
    torch.manual_seed(0)
    cfg = tiny(evict="betae")
    model = GDNModel(cfg).to(torch.float64)
    ids = _batch(cfg)
    valid = ids != cfg.pad_id
    block = model.blocks[0]
    q, k, v, log_alpha, beta = block.attn.project(block.attn_norm(model.tok_emb(ids)), valid)
    _, u = naive_scan(q, k, v, log_alpha, beta)                      # closed forms from the naive quantities
    b = beta[..., None]
    ref = {"betae": u, "enorm": torch.where(b > 0, u / b, 0.0), "bvnorm": b * v}
    for mode, s in ref.items():
        object.__setattr__(model.cfg, "evict", mode)
        m = model(ids, return_stats=True)[1][0]["m"]
        want = s.pow(2).sum((1, 3)).sqrt().masked_fill(~valid, float("-inf"))
        torch.testing.assert_close(m, want, **FWD, msg=lambda msg, mode=mode: f"{mode} score mismatch: {msg}")
    print(f"score variants match closed forms ({'/'.join(ref)}) ok")


def test_generation_parity():
    torch.manual_seed(0)
    cfg = tiny(evict="betae")
    model = GDNModel(cfg).to(torch.float64)
    ids = _batch(cfg, pad_from=49)
    full = model(ids)
    for t in (5, 12, 23, 48):                                       # membership at block b uses only blocks < b
        torch.testing.assert_close(model(ids[:, :t + 1])[:, t], full[:, t], **FWD,
                                   msg=lambda msg, t=t: f"logits[{t}] differ from the prefix forward: {msg}")
    print("generation parity ok (prefix-only logits == full-sequence logits at t in 5,12,23,48)")


def test_pad_never_cached():
    torch.manual_seed(0)
    cfg = tiny(evict="betae")
    model = GDNModel(cfg).to(torch.float64)
    lens = [49, 33, 20]
    ids = torch.full((len(lens), max(lens)), cfg.pad_id, dtype=torch.long)
    for i, n in enumerate(lens):
        ids[i, :n] = torch.randint(1, cfg.vocab_size, (n,))
    logits, stats = model(ids, return_stats=True)
    for l, s in enumerate(stats):
        for i, n in enumerate(lens):
            bad = s["members"][i][s["members"][i] >= 0]
            assert (bad < n).all(), f"pad admitted at layer {l}, row {i}: {bad.tolist()}"
    for i, n in enumerate(lens):
        torch.testing.assert_close(logits[i:i + 1, :n], model(ids[i:i + 1, :n]), **FWD,
                                   msg=lambda msg, i=i: f"row {i} differs from its unpadded forward: {msg}")
    print(f"pads never cached and never read (lens {lens}, {len(stats)} layers) ok")


def test_param_audit():
    from needle_task.model import build_model
    from needle_task.transformer import num_parameters
    V, L, d, h = 28, 4, 256, 4                                       # GDN-L vs transformer-L at the synthetic vocab
    tx = num_parameters(build_model(vocab_size=V, pad_id=0, n_layers=L, d_model=d, d_ff=688, n_heads=h))
    for evict in ("betae", "none"):
        gdn_n = num_parameters(build_gdn_model(vocab_size=V, pad_id=0, n_layers=L, d_model=d, d_ff=592,
                                               n_heads=h, gdn_evict=evict))
        off = gdn_n / tx - 1
        assert abs(off) <= 0.02, f"[{evict}] gdn {gdn_n:,} vs tx {tx:,} is {off:+.2%}, outside the 2% band"
        print(f"param audit: gdn-L(d_ff 592, evict={evict}) {gdn_n:,} vs tx-L(d_ff 688) {tx:,} ({off:+.2%}) ok")


def test_cli_smoke_trainer():
    cmd = [sys.executable, "-m", "needle_task.train", "--task", "s_niah",
           "--model-factory", "needle_task.gdn:build_gdn_model", "--device", "cpu",
           "--n-layers", "1", "--d-model", "32", "--n-heads", "2", "--d-ff", "64",
           "--context-length", "64", "--max-seq-len", "128", "--train-examples", "32",
           "--epochs", "1", "--batch-size", "8", "--generation-examples", "2",
           "--no-curriculum-evict", "--no-progress", "--gdn-cache-w", "8", "--gdn-block", "4",
           "--gdn-chunk", "8", "--gdn-evict", "betae"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True)
    assert r.returncode == 0, f"trainer exited {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    assert "final_generation_exact=" in r.stdout, f"no final generation in stdout:\n{r.stdout[-2000:]}"
    print(f"cli smoke ok ({time.time() - t0:.1f}s): "
          f"{[l for l in r.stdout.splitlines() if l.startswith('final_generation_exact')][0]}")


def _prefix_entropy(ids):
    """Loss of a perfect memorizer: conditional entropy of the next token given the exact prefix.

    Random sequences share short prefixes (32 of them over a 15-symbol alphabet always collide at
    t=0), so this floor -- not zero -- is what "overfits" can mean here."""
    B, T = ids.shape
    keys = [[tuple(r) for r in ids[:, :t + 1].tolist()] for t in range(T - 1)]
    tot = 0.0
    for t in range(T - 1):
        for b in range(B):
            same = [j for j in range(B) if keys[t][j] == keys[t][b]]
            tot -= math.log(sum(int(ids[j, t + 1] == ids[b, t + 1]) for j in same) / len(same))
    return tot / (B * (T - 1))


def test_gdn_overfit_smoke():
    torch.manual_seed(0)
    cfg = tiny(d_model=64, d_ff=128)
    model = GDNModel(cfg)
    ids = torch.randint(1, cfg.vocab_size, (32, 32))               # 32 fixed random sequences
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                                       # tiny tensors: ~4x wall clock otherwise
    t0, losses = time.time(), []
    for _ in range(300):
        loss = _loss(model(ids), ids)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    torch.set_num_threads(threads)
    floor = _prefix_entropy(ids)
    print(f"overfit loss {losses[0]:.3f} -> {losses[-1]:.4f} (floor {floor:.4f}) in {time.time() - t0:.1f}s")
    assert losses[-1] - floor < 0.01, f"did not overfit: {losses[-1]:.4f} vs floor {floor:.4f}"


if __name__ == "__main__":
    test_chunked_matches_naive()
    test_score_fixed_at_write()
    test_topw_membership_matches_bruteforce()
    test_gate_off_equals_pure_gdn()
    test_recency_variant_is_fifo()
    test_score_variants()
    test_grad_checkpoint_bitexact()
    test_generation_parity()
    test_pad_never_cached()
    test_param_audit()
    test_cli_smoke_trainer()
    test_gdn_overfit_smoke()
    print("all gdn checks passed")
