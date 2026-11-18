"""Killable/restartable trainers (needle_task.resume): a run killed after epoch 2 and resumed
in a fresh process must reproduce the uninterrupted run BITWISE on CPU — model parameters and
the done-stub — for both trainers, under a curriculum (stage state + loader generator + RNG are
the fragile parts). --exit-after-epoch simulates the kill; exit code 75 marks a resumable stop."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

COMMON = ("--task copy --context-length 48 --num-needles 1 --needle-length 2 --haystack noise_text "
          "--max-seq-len 128 --train-examples 32 --mem-chunks 2 --chunk-size 8 --window-chunks 1 "
          "--n-layers 1 --d-model 32 --d-ff 64 --n-heads 2 --curriculum --curriculum-evict --stage-gate 0.8 "
          "--stage-max-epochs 1 --epochs 4 --batch-size 8 --lr 1e-3 --seed 0 --device cpu "
          "--generation-examples 2 --locality-examples 2 --stop-at-exact 0")
TOKEN = (f"\"{PY}\" experiments/token_train.py --scorer-layers 1 --scorer-dim 16 --scorer-mode semi --accept-alpha 0 "
         "--search-rows 4 --recovery-defer 1 --evict-sample-temp 1.0 --evict-sample-decay 0.99 "
         "--credit-advantage relative --accept-max-passing 0.05 --ste-centered --quest-shadow --anneal-frac 0.5 "
         "--anneal-soft-eval --anneal-distill-weight 1.0 --trigger-mode rank --quest-topk 2 --no-cuda-graphs "
         + COMMON)
NEEDLE = f"\"{PY}\" -m needle_task.train --model-factory needle_task.model:build_model --no-progress " + COMMON


def run(cmd, save_dir, name, extra=""):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run(f"{cmd} --save-dir {save_dir} --wandb-name {name} {extra}", shell=True, cwd=ROOT,
                       env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def check(cmd, label):
    import torch
    with tempfile.TemporaryDirectory() as d:
        rc, out = run(cmd, d, "full")
        assert rc == 0, f"{label} uninterrupted run failed:\n{out[-3000:]}"
        rc, out = run(cmd, d, "split", "--exit-after-epoch 2")
        assert rc == 75, f"{label} expected exit 75 after the simulated kill, got {rc}:\n{out[-3000:]}"
        rs = torch.load(Path(d) / "split.resume.pt", map_location="cpu", weights_only=False)
        assert rs["epoch"] == 2 and not rs.get("done"), "resume checkpoint must sit at epoch 2"
        rc, out = run(cmd, d, "split")
        assert rc == 0 and "[resume] split: continuing at epoch 3/4" in out, f"{label} resume failed:\n{out[-3000:]}"
        a = torch.load(Path(d) / "full.pt", map_location="cpu", weights_only=False)["model_state_dict"]
        b = torch.load(Path(d) / "split.pt", map_location="cpu", weights_only=False)["model_state_dict"]
        assert a.keys() == b.keys()
        bad = [k for k in a if not torch.equal(a[k], b[k])]
        assert not bad, f"{label}: resumed run diverged from the uninterrupted run in {len(bad)} tensors, e.g. {bad[:3]}"
        stub = torch.load(Path(d) / "split.resume.pt", map_location="cpu", weights_only=False)
        assert stub.get("done") and stub["epoch"] == 4, "completed run must leave a done-stub"
        print(f"{label}: interrupted+resumed == uninterrupted ({len(a)} tensors bitwise)")


def test_needle_trainer_resume():
    check(NEEDLE, "needle_task.train")


def test_needle_trainer_dropout_resume():
    check(NEEDLE + " --dropout 0.1 --grad-checkpoint", "needle_task.train dropout")


def test_token_trainer_resume():
    check(TOKEN, "token_train")


if __name__ == "__main__":
    test_needle_trainer_resume()
    test_token_trainer_resume()
    print("test_resume ok")
