"""Information-theoretic exploration (--evict-explore-budget, 2026-08-23): a scheduled
per-SEQUENCE budget of expected non-greedy decisions, spent by a feedback-controlled
temperature. Pins: (1) the controller converges onto the budget and respects its 2x clamp;
(2) the endpoint is GREEDY (temperature exactly 0 before the run ends); (3) the measurement
is the advertised quantity at both extremes; (4) the real trainer runs the whole schedule."""

import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from token_train import explore_measure, explore_temp  # noqa: E402


def test_controller_converges_and_clamps():
    c, tgt, T = 10.0, 3.0, None                              # plant: measured = c * T
    for _ in range(25):
        T = explore_temp(T, None if T is None else c * T, tgt, T0=1.0, eta=0.5)
    assert abs(c * T - tgt) < 0.1, f"controller missed the budget: {c * T:.3f} vs {tgt}"
    assert explore_temp(1.0, 0.01, 3.0, 1.0, 0.5) == 2.0, "raise clamp is 2x per epoch"
    assert explore_temp(1.0, 300.0, 3.0, 1.0, 0.5) == 0.5, "cut clamp is 0.5x per epoch"
    assert explore_temp(0.7, 5.0, 0.04, 1.0, 0.5) == 0.0, "target <= 0.05 pins greedy"
    assert explore_temp(0.0, 5.0, 3.0, 1.0, 0.5) == 0.0, "a zeroed temperature never resurrects"
    assert explore_temp(None, None, 3.0, 1.0, 0.5) == 1.0, "first hard epoch starts at T0"
    print(f"controller ok (converged to measured {c * T:.3f} on budget {tgt}; clamps + endpoint pinned)")


def test_measure_extremes():
    E, B, S = 12, 4, 17
    sharp = torch.zeros(E, B, S); sharp[..., 3] = -100.0     # one dominant argmin per slate
    assert float(explore_measure(sharp, T=1.0)) < 1e-6, "a decisive policy explores ~nothing"
    flat = torch.zeros(E, B, S)                              # uniform slate: q = 1/S per decision
    want = E * (1 - 1 / S)
    got = float(explore_measure(flat, T=1.0))
    assert abs(got - want) < 1e-4, f"flat slate: {got:.4f} vs E(1-1/S)={want:.4f}"
    assert float(explore_measure(flat, T=1.0, norm=True)) >= 0
    print(f"measure ok (sharp ~0; flat {got:.3f} == E(1-1/S))")


APEX_SMOKE = ("--trigger-mode rank --n-layers 2 --d-model 64 --n-heads 2 --d-ff 128 --scorer-layers 1 "
              "--scorer-dim 16 --scorer-mode semi --accept-alpha 0 --search-rows 64 "
              "--recovery-defer 8 --evict-sample-temp 1.0 --evict-sample-decay 0.99 "
              "--credit-advantage relative --accept-max-passing 0.05 --ste-centered "
              "--grad-checkpoint --anneal-frac 0.1 --anneal-soft-eval --anneal-distill-weight 1.0")
KHOP = ("--task khop --context-length 100 --payload-vocab-size 4 --khop-k 4 --mem-chunks 3 "
        "--window-chunks 1 --chunk-size 8 --train-examples 128 --batch-size 16 --epochs 12 "
        "--lr 1e-3 --seed 0 --recovery-warmup 2 --generation-examples 4 --wandb-mode disabled "
        "--device cpu --no-curriculum-evict --evict-explore-budget 2.0")


def test_trainer_smoke_endpoint_greedy():
    cmd = [sys.executable, "experiments/token_train.py"] + (APEX_SMOKE + " " + KHOP).split()
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, f"trainer exited {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    expl = [l.strip() for l in r.stdout.splitlines() if l.strip().startswith("explore:")]
    assert expl, "budget mode printed no explore lines"
    assert "T=1.000" in expl[0], f"first hard epoch must start at T0: {expl[0]}"
    assert "T=0.000" in expl[-1], f"endpoint must be greedy: {expl[-1]}"
    assert any("measured=" in l and "nan" not in l for l in expl[1:]), "measurement never landed"
    print(f"trainer smoke ok: {expl[0]}  ...  {expl[-1]}")


if __name__ == "__main__":
    test_controller_converges_and_clamps()
    test_measure_extremes()
    test_trainer_smoke_endpoint_greedy()
