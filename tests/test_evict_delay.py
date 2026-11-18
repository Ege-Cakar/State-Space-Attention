"""Delayed eviction (--evict-delay K, after DMS, arXiv:2506.05345).

The contract under test: live (scored) capacity is Ml = M - K; a chunk the scorer drops at
chunk step k stays READABLE at steps k+1 .. k+K and is deleted after; decisions are
irrevocable and dropped chunks never re-enter the slate; total readable never exceeds M.
K = 0 must reproduce the pre-delay machinery exactly.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.ssa_parallel import (Membership, forward_parallel, live_mem, replay,  # noqa: E402
                                      ste_weights)


def _cfg(M=6, K=0, w=1, C=4):
    return SimpleNamespace(mem_chunks=M, window_chunks=w, chunk_size=C, evict_delay=K,
                           ste_temp=1.0, dropout=0.0, score_ema=0.0, score_norm=False)


def _decide_mod(e, k, full_ids):
    """Deterministic, id-dependent, batch-varying policy for reference checks."""
    return ((full_ids * 7 + 3) % 13 + full_ids.cumsum(1)).argmin(1)


def _reference(B, T, cfg, decide):
    """Naive per-row simulator: python lists for the live memory, an explicit expiry list for
    the tail. Returns readable-set and live-list per (row, step) plus the decision log."""
    M, w, K = cfg.mem_chunks, cfg.window_chunks, cfg.evict_delay
    Ml = M - K
    live = [[] for _ in range(B)]
    tail = [[] for _ in range(B)]                     # (chunk, last readable step)
    readable, live_log, dec_log = {}, {}, [[] for _ in range(B)]
    e = 0
    for k in range(T):
        for b in range(B):
            tail[b] = [(c, exp) for c, exp in tail[b] if exp >= k]
            readable[b, k] = set(live[b]) | {c for c, _ in tail[b]}
            live_log[b, k] = list(live[b])
        if k >= w:
            if len(live[0]) < Ml:
                for b in range(B):
                    live[b].append(k - w)
            else:
                full = torch.tensor([live[b] + [k - w] for b in range(B)])
                drop = decide(e, k, full)
                for b in range(B):
                    victim = full[b, drop[b]].item()
                    dec_log[b].append(victim)
                    live[b] = [c for c in full[b].tolist() if c != victim]
                    if K:
                        tail[b].append((victim, k + K))
                e += 1
    return readable, live_log, dec_log


def test_replay_matches_reference():
    torch.manual_seed(0)
    for K in (0, 2, 3):
        cfg = _cfg(M=6, K=K)
        B, T = 3, 24
        mem = replay(B, T, cfg, torch.device("cpu"), _decide_mod)
        readable, live_log, dec_log = _reference(B, T, cfg, _decide_mod)
        Ml = live_mem(cfg)
        assert mem.residents.shape == (B, T, 6) and mem.valid.shape == (T, 6)
        assert mem.cands.shape[2] == Ml + 1 and mem.keep.shape[2] == Ml
        assert mem.E == max(T - cfg.window_chunks - Ml, 0)
        for b in range(B):
            assert mem.decisions[b].tolist() == dec_log[b], f"decision log diverged (K={K})"
            for k in range(T):
                vis = mem.residents[b, k][mem.valid[k] & (mem.residents[b, k] >= 0)]
                assert set(vis.tolist()) == readable[b, k], f"readable set diverged (K={K}, k={k})"
                assert sorted(mem.residents[b, k, :Ml][mem.residents[b, k, :Ml] >= 0].tolist()) \
                    == sorted(live_log[b, k]), f"live set diverged (K={K}, k={k})"
                assert len(readable[b, k]) <= cfg.mem_chunks, "budget violated"
    print("replay matches the naive reference at K in (0, 2, 3); readable never exceeds M")


def test_tail_visibility_window():
    cfg = _cfg(M=6, K=2)
    B, T, w, Ml = 2, 26, cfg.window_chunks, live_mem(cfg)
    mem = replay(B, T, cfg, torch.device("cpu"), _decide_mod)
    vis = torch.zeros(B, T, T, dtype=torch.bool)      # (row, step, chunk) readable via memory
    for b in range(B):
        for k in range(T):
            for c in mem.residents[b, k][mem.valid[k] & (mem.residents[b, k] >= 0)].tolist():
                vis[b, k, c] = True
    for b in range(B):
        for e in range(mem.E):
            k_e, c = w + Ml + e, int(mem.decisions[b, e])
            for k in range(k_e + 1, T):               # readable k_e+1..k_e+K, deleted after
                assert vis[b, k, c].item() == (k <= k_e + cfg.evict_delay), \
                    f"chunk {c} dropped at step {k_e}: wrong visibility at step {k}"
    print("every dropped chunk is readable exactly K extra steps, then gone for good")


def test_ste_weights_delay_alignment():
    cfg = _cfg(M=6, K=2)
    B, T, w, Ml = 2, 20, cfg.window_chunks, live_mem(cfg)
    mem = replay(B, T, cfg, torch.device("cpu"), _decide_mod)
    d = torch.rand(B, mem.E, Ml + 1, requires_grad=True)
    ws = ste_weights(d, mem, cfg, T)
    assert ws.shape == (B, T, 6)
    assert torch.all(ws == 1.0), "STE weights must forward as exactly 1"
    ws.sum().backward()
    g = d.grad.abs().sum(dim=(0, 1))
    assert g[:Ml].gt(0).all(), "live slots must carry decision gradient"
    ws2 = ste_weights(torch.rand(B, mem.E, Ml + 1), mem, cfg, T)
    live_rows = ws2[:, : min(T, w + Ml + 1)]
    assert torch.all(live_rows == 1.0), "pre-decision rows are all-ones"
    # tail columns are constant builders (torch.ones), so no gradient path exists by construction
    print("STE weights: [B, T, M] with forward 1, gradient on live slots, ones prefix at w+Ml+1")


def test_forward_paths_agree_with_delay():
    torch.manual_seed(1)
    from needle_task.ssa import build_ssa_model
    cfg = _cfg(M=4, K=2, C=4)
    model = build_ssa_model(vocab_size=31, pad_id=0, max_seq_len=256, n_layers=1, d_model=32,
                            n_heads=2, d_ff=64, dropout=0.0, chunk_size=cfg.chunk_size,
                            mem_chunks=4, window_chunks=1, evict_delay=2)
    ids = torch.randint(1, 31, (2, 64))
    mem = replay(2, 16, model.cfg, torch.device("cpu"), _decide_mod)
    with torch.no_grad():
        lg_gather = forward_parallel(model, ids, mem, use_flex=False)
        lg_flex = forward_parallel(model, ids, mem, use_flex=True)
    torch.testing.assert_close(lg_gather, lg_flex, atol=2e-5, rtol=2e-5)
    print("gather and flex forwards agree under a delayed-eviction membership")


def test_validate_args_guards():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from token_train import parse_args, validate_args
    base = ["--task", "khop", "--mem-chunks", "16"]

    def parse(extra):
        saved, sys.argv = sys.argv, ["token_train.py"] + base + extra
        try:
            return validate_args(parse_args())
        finally:
            sys.argv = saved

    assert parse(["--evict-delay", "2"]).evict_delay == 2
    for bad in (["--evict-delay", "15"], ["--evict-delay", "-1"],
                ["--evict-delay", "2", "--anneal-frac", "0.3"],
                ["--evict-delay", "2", "--oracle-membership"],
                ["--evict-delay", "2", "--position-mode", "reindex"]):
        try:
            parse(bad)
            raise AssertionError(f"guard failed to fire: {bad}")
        except ValueError:
            pass
    print("validate_args: delay bounds and the untested combinations all refuse")




def test_random_eviction():
    """--evict-mode random (the baseline-bank floor control, 2026-08-15): uniform choice over the
    slate. Valid membership, every decision in-slate, roughly uniform over slate positions, and
    the no-scorer guard refuses scorer-dependent flags."""
    from needle_task.ssa_parallel import decide_random, replay

    torch.manual_seed(0)
    cfg = _cfg(M=6, K=0)
    counts = torch.zeros(7)
    for _ in range(150):
        mem = replay(2, 20, cfg, torch.device("cpu"), decide_random())
        assert (mem.decisions >= 0).all() and mem.E == 13
        for b in range(2):
            for e in range(mem.E):
                counts[(mem.cands[b, e] == mem.decisions[b, e]).nonzero()[0, 0]] += 1
    frac = counts / counts.sum()
    assert (frac > 0.09).all() and (frac < 0.20).all(), f"not uniform over the slate: {frac.tolist()}"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from token_train import parse_args, validate_args
    saved, sys.argv = sys.argv, ["t", "--task", "khop", "--evict-mode", "random", "--retrieve",
                                 "--recovery-defer", "8", "--head-decide", "--head-arch", "v31",
                                 "--retrieve-propose", "1"]
    try:
        try:
            validate_args(parse_args())
            raise AssertionError("no-scorer guard failed to fire for random mode")
        except ValueError:
            pass
    finally:
        sys.argv = saved
    print("random eviction ok (uniform over the slate, in-slate decisions, guard fires)")


if __name__ == "__main__":
    test_replay_matches_reference()
    test_tail_visibility_window()
    test_ste_weights_delay_alignment()
    test_forward_paths_agree_with_delay()
    test_validate_args_guards()
    test_random_eviction()
