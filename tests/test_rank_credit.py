"""Full-slate ranking credit (2026-08-23, --rank-weight): the recovery search measures a
counterfactual utility for EVERY candidate; ranking_credit fits the scorer to that whole
ordering. Pins: (1) scores aligned with utilities cost less than anti-aligned (the loss IS a
ranking loss); (2) gradient reaches sel_scores; (3) zero-information rows are skipped, not
faked; (4) the real trainer runs end to end with the flag on and exports the field."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from needle_task.ssa import build_ssa_model  # noqa: E402
from needle_task.ssa_parallel import decide_recency, replay  # noqa: E402
from parallel_train import ranking_credit  # noqa: E402


def _setup():
    torch.manual_seed(0)
    model = build_ssa_model(vocab_size=31, pad_id=0, max_seq_len=256, n_layers=1, d_model=32,
                            n_heads=2, d_ff=64, dropout=0.0, chunk_size=4, mem_chunks=3,
                            window_chunks=1)
    C = model.cfg.chunk_size
    B, T = 2, 12
    mem = replay(B, T, model.cfg, torch.device("cpu"), decide_recency(C))
    E, Ml = mem.E, model.cfg.mem_chunks
    sel_ids = (mem.cands * C).permute(1, 0, 2).contiguous()          # [E, B, Ml+1] chunk STARTS
    sel_scores = torch.randn(E, B, Ml + 1, requires_grad=True)
    args = SimpleNamespace(rank_temp=1.0)
    return model, mem, sel_ids, sel_scores, args, C


def _field_for(mem, C, b, utilities):
    starts = mem.decisions[b] * C                                    # every evicted chunk, in order
    losses = 1.0 - torch.tensor(utilities, dtype=torch.float)        # base 1.0 -> u = utilities
    return [(b, starts, losses, 1.0)]


def test_aligned_beats_antialigned():
    model, mem, sel_ids, sel_scores, args, C = _setup()
    E = mem.E
    with torch.no_grad():                                            # score each evicted chunk at its
        for t in range(E):                                           # own step: high score = keep
            for b in range(2):
                j = (sel_ids[t, b] == mem.decisions[b, t] * C).nonzero()[0, 0]
                sel_scores[t, b, j] = float(t)                       # later-evicted chunks score higher
    up = [float(t) for t in range(E)]                                # utility rises with eviction step
    La, ra, _ = ranking_credit(sel_scores, sel_ids, mem, _field_for(mem, C, 0, up), C, args)
    Lb, rb, _ = ranking_credit(sel_scores, sel_ids, mem, _field_for(mem, C, 0, up[::-1]), C, args)
    assert ra == rb == 1 and float(La) < float(Lb), \
        f"aligned ordering must cost less: {float(La):.4f} vs {float(Lb):.4f}"
    print(f"listwise loss ranks: aligned {float(La):.4f} < anti-aligned {float(Lb):.4f}")


def test_gradient_reaches_scores_and_degenerate_rows_skip():
    model, mem, sel_ids, sel_scores, args, C = _setup()
    E = mem.E
    L, rows, cands = ranking_credit(sel_scores, sel_ids, mem,
                                    _field_for(mem, C, 1, list(range(E))), C, args)
    assert rows == 1 and cands == E
    L.backward()
    assert sel_scores.grad is not None and float(sel_scores.grad.abs().sum()) > 0
    L0, r0, _ = ranking_credit(sel_scores.detach().clone().requires_grad_(True), sel_ids, mem,
                               _field_for(mem, C, 1, [0.5] * E), C, args)
    assert r0 == 0 and float(L0) == 0.0, "a flat utility field carries no information: skip it"
    print(f"gradient flows to sel_scores over {cands} candidates; flat field skipped")


def test_noise_field_teaches_nothing():
    """The 2026-08-24 fix: targets from RAW relative improvements, rows weighted
    by their best improvement — a noise field (~0.2% relative) must be near-silent next to a
    real one. The v1 standardization laundered noise into confident targets; this pins its
    absence."""
    model, mem, sel_ids, sel_scores, args, C = _setup()
    E = mem.E
    strong = [0.3 * t / max(E - 1, 1) for t in range(E)]      # up to 30% relative improvement
    noise = [0.002 * ((-1) ** t) for t in range(E)]           # +-0.2%: measurement noise
    s1 = sel_scores.detach().clone().requires_grad_(True)
    L1, _, _ = ranking_credit(s1, sel_ids, mem, _field_for(mem, C, 0, strong), C, args)
    L1.backward(); g_strong = float(s1.grad.abs().sum())
    s2 = sel_scores.detach().clone().requires_grad_(True)
    L2, _, _ = ranking_credit(s2, sel_ids, mem, _field_for(mem, C, 0, noise), C, args)
    L2.backward(); g_noise = float(s2.grad.abs().sum())
    assert g_noise < 0.05 * g_strong, f"noise grad {g_noise:.5f} vs strong {g_strong:.5f}"
    print(f"noise field ~silent: grad {g_noise:.5f} vs strong-field {g_strong:.5f}")


APEX_SMOKE = ("--trigger-mode rank --n-layers 2 --d-model 64 --n-heads 2 --d-ff 128 --scorer-layers 1 "
              "--scorer-dim 16 --scorer-mode semi --accept-alpha 0 --search-rows 64 "
              "--recovery-defer 8 --evict-sample-temp 1.0 --evict-sample-decay 0.99 "
              "--credit-advantage relative --accept-max-passing 0.05 --ste-centered "
              "--grad-checkpoint --anneal-frac 0.1 --anneal-soft-eval --anneal-distill-weight 1.0")
KHOP = ("--task khop --context-length 100 --payload-vocab-size 4 --khop-k 4 --mem-chunks 3 "
        "--window-chunks 1 --chunk-size 8 --train-examples 128 --batch-size 16 --epochs 12 "
        "--lr 1e-3 --seed 0 --recovery-warmup 2 --generation-examples 4 --wandb-mode disabled "
        "--device cpu --no-curriculum-evict --rank-weight 1.0")
# --no-curriculum-evict is load-bearing: the default ladder's stage 0 clips the context to ~31
# characters, giving ZERO evictions -> empty field -> the rank path silently never fires (the
# 2026-08-23 probe found the first smoke asserting rc 0 on exactly that nothing).


def test_trainer_smoke_with_rank_weight():
    cmd = [sys.executable, "experiments/token_train.py"] + (APEX_SMOKE + " " + KHOP).split()
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, f"trainer exited {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    base = subprocess.run([sys.executable, "experiments/token_train.py"]
                          + (APEX_SMOKE + " " + KHOP).split()[:-2], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=1800)
    assert base.returncode == 0
    lines = [l for l in r.stdout.splitlines() if l.startswith("epoch=")]
    blines = [l for l in base.stdout.splitlines() if l.startswith("epoch=")]
    assert lines[-1] != blines[-1], \
        "rank-weight 1.0 left the final epoch bit-identical to rank-weight 0: the term never fired"
    print("trainer smoke ok: --rank-weight 1.0 fires (final epoch diverges from the rank-0 twin)")


if __name__ == "__main__":
    test_aligned_beats_antialigned()
    test_gradient_reaches_scores_and_degenerate_rows_skip()
    test_noise_field_teaches_nothing()
    test_trainer_smoke_with_rank_weight()
