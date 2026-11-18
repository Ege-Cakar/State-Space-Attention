"""--quest-topk (2026-08-24): Quest as the recovery search's proposer. The one
thing the filter must never do is KILL recovery — searching only the top-K Quest-ranked
candidates (plus the forced fallback pass) has to keep acceptances flowing on the task where
the unfiltered search demonstrably accepts (the headless khop smoke). Also pins the guard:
the flag refuses to run without --quest-shadow's hooks."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_headless_recovery import APEX_SMOKE, KHOP  # noqa: E402  (includes --quest-shadow)


def test_quest_topk_keeps_acceptances():
    cmd = [sys.executable, "experiments/token_train.py"] + (APEX_SMOKE + " " + KHOP).split() \
        + ["--quest-topk", "8"]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, f"trainer exited {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    recs = [int(m.group(1)) for m in re.finditer(r"rec\[trig/rec/red\]=\d+/(\d+)", r.stdout)]
    assert recs and any(n > 0 for n in recs), \
        f"quest-topk filtered recovery to death across {len(recs)} epochs"
    print(f"quest-topk ok ({sum(recs)} acceptances with an 8-candidate Quest proposer)")


def test_quest_topk_requires_shadow():
    sys.path.insert(0, str(ROOT / "experiments"))
    from token_train import parse_args, validate_args
    saved, sys.argv = sys.argv, ["t", "--task", "khop", "--quest-topk", "8"]
    try:
        try:
            validate_args(parse_args())
            raise AssertionError("--quest-topk without --quest-shadow must be refused")
        except ValueError:
            print("guard ok (--quest-topk requires --quest-shadow)")
    finally:
        sys.argv = saved


if __name__ == "__main__":
    test_quest_topk_requires_shadow()
    test_quest_topk_keeps_acceptances()
