"""GPU regression for --diagnostic-every (khopserve, 2026-08-23): the policy
diagnostics must survive the COMPILED hard-phase path on a real GPU. The original bug —
scorer_gradient_diagnostics calling autograd.grad(retain_graph=True) through the compiled
flex backward (donated buffers) — killed every khopserve learned row on its first hard-phase
diagnostic step, and was invisible to every CPU smoke (eager attention) and every
wandb-disabled run. This test runs the EXACT production shape: GPU, compiled flex, soft
phase crossing into hard, --diagnostic-every 1. It SKIPS loudly without CUDA."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APEX_SMOKE = ("--trigger-mode rank --n-layers 2 --d-model 64 --n-heads 2 --d-ff 128 --scorer-layers 1 "
              "--scorer-dim 16 --scorer-mode semi --accept-alpha 0 --search-rows 64 "
              "--recovery-defer 8 --evict-sample-temp 1.0 --evict-sample-decay 0.99 "
              "--credit-advantage relative --accept-max-passing 0.05 --ste-centered "
              "--grad-checkpoint --anneal-frac 0.34 --anneal-soft-eval --anneal-distill-weight 1.0")
KHOP = ("--task khop --context-length 100 --payload-vocab-size 4 --khop-k 4 --mem-chunks 3 "
        "--window-chunks 1 --chunk-size 8 --train-examples 64 --batch-size 16 --epochs 3 "
        "--lr 1e-3 --seed 0 --recovery-warmup 1 --generation-examples 4 --wandb-mode disabled "
        "--device cuda --no-curriculum-evict --diagnostic-every 1")


def test_diagnostics_survive_compiled_hard_phase():
    import torch
    if not torch.cuda.is_available():
        if __name__ != "__main__":
            import pytest
            pytest.skip("CUDA required for this test")
        print("SKIP (no CUDA): test_diagnostics_survive_compiled_hard_phase pins a GPU-only crash")
        return
    cmd = [sys.executable, "experiments/token_train.py"] + (APEX_SMOKE + " " + KHOP).split()
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, \
        f"--diagnostic-every died on the compiled hard phase\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    print("gpu diag smoke ok: policy diagnostics survive the compiled hard phase")


if __name__ == "__main__":
    test_diagnostics_survive_compiled_hard_phase()
