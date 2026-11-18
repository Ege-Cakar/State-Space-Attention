"""--quest-shadow (2026-08-16): the training-free Quest bound logged against every flush's
verified search outcomes. Under test: the vectorized bound identity, its soundness as an upper
bound, flush_scores' exact-logit table against a brute-force recount on a real membership, the
outcome join, and the heads-regime guard."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from experiments.quest_shadow import flush_scores, install_qkv_hooks, join_outcomes, epoch_metrics  # noqa: E402


def test_bound_identity_and_soundness():
    """relu(q) @ mx + (q - relu(q)) @ mn == sum_i max(q_i mn_i, q_i mx_i) (the replay's loop
    form), and with (mn, mx) the channel extrema of a key set, the bound dominates every true
    logit (Quest section 3.4's guarantee)."""
    torch.manual_seed(0)
    q = torch.randn(64, 32)
    keys = torch.randn(64, 8, 32)
    mn, mx = keys.min(1).values, keys.max(1).values
    fast = q.clamp(min=0).mul(mx).sum(-1) + q.clamp(max=0).mul(mn).sum(-1)
    slow = torch.maximum(q * mn, q * mx).sum(-1)
    torch.testing.assert_close(fast, slow)
    logits = torch.einsum("bd,bkd->bk", q, keys)
    assert (fast[:, None] >= logits - 1e-5).all(), "the bound must dominate every true logit"
    print("bound identity ok; bound >= every in-chunk logit on 64 random chunks")


def _tiny():
    from needle_task.ssa import build_ssa_model
    torch.manual_seed(1)
    model = build_ssa_model(vocab_size=29, pad_id=0, max_seq_len=256, n_layers=2, d_model=32,
                            n_heads=2, d_ff=64, dropout=0.0, chunk_size=8, mem_chunks=4,
                            window_chunks=1)
    ids = torch.randint(1, 29, (3, 96))
    amask = torch.zeros(3, 96, dtype=torch.bool)
    amask[:, 80:92] = True
    from needle_task.ssa_parallel import forward_parallel, n_chunks, replay
    decide = lambda e, k, full_ids: ((full_ids * 7 + 3) % 13 + full_ids.cumsum(1)).argmin(1)
    mem = replay(3, n_chunks(96, 8), model.cfg, torch.device("cpu"), decide)
    return model, ids, amask, mem, forward_parallel


def test_flush_scores_recount():
    """exact[b, t] from the vectorized path == brute force max over answer queries of the max
    rotated q.k logit into chunk t, recomputed the replay's way (per-position loops)."""
    from needle_task.ssa import apply_rope, rope_tables
    model, ids, amask, mem, forward_parallel = _tiny()
    grabs, hooks = install_qkv_hooks(model)
    with torch.no_grad():
        forward_parallel(model, ids, mem)
    for h in hooks:
        h.remove()
    qs = flush_scores(model, ids, amask, mem, grabs)
    C, H = model.cfg.chunk_size, model.cfg.n_heads
    Dh = model.cfg.d_model // H
    B, T = 3, mem.residents.size(1)
    cos, sin = rope_tables(torch.arange(T * C).view(T, C), Dh, model.cfg.rope_theta,
                           grabs[0].dtype)
    for b in range(B):
        ans = amask[b].nonzero().flatten().tolist()
        for t in (0, 3, T - 1):
            best_e, best_b = -float("inf"), -float("inf")
            for li in range(len(model.blocks)):
                qkv = grabs[li][:, :T * C].view(B, T, C, 3, H, Dh).permute(3, 0, 1, 4, 2, 5)
                q = apply_rope(qkv[0], cos[None, :, None], sin[None, :, None])
                k = apply_rope(qkv[1], cos[None, :, None], sin[None, :, None])
                qf = q.permute(0, 2, 1, 3, 4).reshape(B, H, T * C, Dh)
                kf = k.permute(0, 2, 1, 3, 4)
                for h in range(H):
                    kk = kf[b, h, t]                           # [C, Dh]
                    mn, mx = kk.min(0).values, kk.max(0).values
                    for a in ans:
                        qh = qf[b, h, a]
                        best_e = max(best_e, float((qh @ kk.T).max()))
                        best_b = max(best_b, float(torch.maximum(qh * mn, qh * mx).sum()))
            torch.testing.assert_close(qs["exact"][b, t], torch.tensor(best_e))
            torch.testing.assert_close(qs["bound"][b, t], torch.tensor(best_b))
            assert qs["bound"][b, t] >= qs["exact"][b, t] - 1e-5
    assert torch.isfinite(qs["trig"]).all(), "every row here has evictions and residents"
    print("flush_scores recount ok (exact + bound match the per-position loops; trig finite)")


def test_join_and_epoch_metrics():
    """Hand-built outcomes: candidates at token starts, accepted = the chunk Quest ranks top for
    row 0 (hit) and ranks bottom for row 1 (miss); row 2 has no accept (trigger negative)."""
    C = 8
    bound = torch.tensor([[0.,  9., 1., 2.], [0., 9., 1., 2.], [0., 5., 4., 3.]])
    qs = dict(bound=bound, exact=bound.clone(), trig=torch.tensor([1.5, 1.0, -2.0]), C=C)
    ev = {"searched": [(0, [1 * C, 2 * C, 3 * C]), (1, [1 * C, 2 * C, 3 * C]),
                       (2, [1 * C, 2 * C, 3 * C])],
          "accepted": [(0, 1 * C, 0.0), (1, 2 * C, 0.0)]}
    acc = {"top1": [], "auc": [], "exact_auc": [], "trig": []}
    join_outcomes(qs, ev, acc)
    assert acc["top1"] == [1.0, 0.0]
    assert acc["auc"][0] == 1.0 and acc["auc"][1] == 0.0
    assert [l for _, l in acc["trig"]] == [True, True, False]
    m = epoch_metrics(acc)
    assert m["train/quest_top1"] == 0.5 and m["train/quest_auc"] == 0.5
    assert m["train/quest_events"] == 2 and m["train/quest_trigger_auc"] == 1.0
    assert all(len(v) == 0 for v in acc.values()), "epoch_metrics must drain the accumulator"
    print("join + epoch metrics ok (hit/miss/negative all land where they should)")


def test_guard():
    from token_train import parse_args, validate_args
    saved, sys.argv = sys.argv, ["t", "--task", "khop", "--quest-shadow", "--retrieve",
                                 "--retrieve-propose", "1", "--recovery-defer", "8"]
    try:
        try:
            validate_args(parse_args())
            raise AssertionError("quest-shadow + heads must refuse")
        except ValueError:
            pass
    finally:
        sys.argv = saved
    print("guard ok (--quest-shadow refuses the head-decide regime)")


if __name__ == "__main__":
    test_bound_identity_and_soundness()
    test_flush_scores_recount()
    test_join_and_epoch_metrics()
    test_guard()
