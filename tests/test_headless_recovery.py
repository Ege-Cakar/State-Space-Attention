"""The headless flush must produce ACCEPTED recoveries on long-answer tasks (2026-08-18):
the heads path always windowed acceptance around its nominated anchor; the
headless path fell back to the full-answer mean, which dilutes a verified single-chunk fix
~25x on khop-length answers — khopfix3/warm2 trained 140+ epochs with thousands of triggers
and ZERO acceptances, and the policies collapsed without the recovery estimator. The fix
anchors each row at its worst answer position (the label replaces the head). This test runs
the REAL trainer on the failing task class and asserts acceptances flow; it is the smoke the
assoc-only twins could not be (4-token answers never dilute)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APEX_SMOKE = ("--trigger-mode rank --n-layers 2 --d-model 64 --n-heads 2 --d-ff 128 --scorer-layers 1 "
              "--scorer-dim 16 --scorer-mode semi --accept-alpha 0 --search-rows 64 "
              "--recovery-defer 8 --evict-sample-temp 1.0 --evict-sample-decay 0.99 "
              "--credit-advantage relative --accept-max-passing 0.05 --ste-centered "
              "--grad-checkpoint --quest-shadow --anneal-frac 0.3 --anneal-soft-eval "
              "--anneal-distill-weight 1.0")
KHOP = ("--task khop --context-length 100 --payload-vocab-size 4 --khop-k 4 --mem-chunks 3 "
        "--window-chunks 1 --chunk-size 8 --train-examples 128 --batch-size 16 --epochs 40 "
        "--lr 1e-3 --seed 0 --recovery-warmup 2 --curriculum-evict --stage-gate 0.8 "
        "--stage-max-epochs 5 --generation-examples 4 --wandb-mode disabled --device cpu")


def test_headless_recovery_accepts_on_khop():
    cmd = [sys.executable, "experiments/token_train.py"] + (APEX_SMOKE + " " + KHOP).split()
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, f"trainer exited {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    import re
    recs = [int(m.group(1)) for m in re.finditer(r"rec\[trig/rec/red\]=\d+/(\d+)", r.stdout)]
    assert recs and any(n > 0 for n in recs), \
        f"headless flush accepted NOTHING on khop across {len(recs)} epochs (the dilution bug)"
    print(f"headless khop recovery ok ({sum(recs)} acceptances over {len(recs)} epochs)")


if __name__ == "__main__":
    test_rank_trigger_stashes_worst_budget()
    test_liveness_guard_kills_starved_run()
    test_headless_recovery_accepts_on_khop()


def test_rank_trigger_stashes_worst_budget():
    """--trigger-mode rank must stash the worst `cap` rows regardless of absolute loss (the
    threshold mode returned rr counts but stashed NOTHING once train loss memorized below 0.5
    — round-2 starvation). Unit-level: tiny losses still fill the buffer, worst-first."""
    import argparse

    import torch

    sys.path.insert(0, str(ROOT / "experiments"))
    from token_train import stash_recovery

    args = argparse.Namespace(recovery_trigger=0.5, recovery_max=0, recovery_frac=0.25,
                              trigger_mode="rank")
    ids = torch.arange(80).view(8, 10)
    amask = torch.ones(8, 10, dtype=torch.bool)
    per_ex = torch.tensor([0.01, 0.02, 0.30, 0.03, 0.04, 0.09, 0.005, 0.07])  # ALL below 0.5
    buf = []
    n_fired = stash_recovery(buf, ids, amask, list(range(8)), per_ex, args)
    assert n_fired == 0, "rr keeps its above-threshold meaning"
    assert len(buf) == 1 and buf[0][0].size(0) == 2, "worst 25% of 8 rows = 2 stashed"
    assert buf[0][2] == [2, 5], "worst-first: rows 2 (0.30) then 5 (0.09)"
    args.trigger_mode = "threshold"
    buf2 = []
    stash_recovery(buf2, ids, amask, list(range(8)), per_ex, args)
    assert not buf2, "threshold mode stashes nothing below the bar (the frozen behavior)"
    print("rank trigger ok (stashes worst budget at any loss scale; threshold mode frozen)")


def test_liveness_guard_kills_starved_run():
    """The fail-fast guard: an impossible acceptance bar must RAISE within
    --recovery-liveness-epochs instead of training to completion with a dead estimator."""
    cmd = [sys.executable, "experiments/token_train.py"] + (
        APEX_SMOKE + " " + KHOP).split() + [
        "--recovery-accept", "1000000", "--recovery-liveness-epochs", "4",
        "--anneal-frac", "0.1", "--no-curriculum-evict"]
    # --no-curriculum-evict (2026-08-24): the guard now counts only epochs where candidates
    # were actually SEARCHED (empty plans are not starvation), and the ladder's early rungs at mem 3
    # are fully resident, searching nothing.
    # Full context from epoch 1 gives the search real candidates so true starvation fires.
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    assert r.returncode != 0 and "STARVED" in (r.stdout + r.stderr), \
        f"guard failed to fire: rc={r.returncode}\n{(r.stdout + r.stderr)[-1500:]}"
    print("liveness guard ok (starved run killed with the diagnostic)")
