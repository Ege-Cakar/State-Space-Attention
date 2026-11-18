"""--lr-decay cosine (2026-08-18): the khopfix2 residual was constant-lr wobble at the final
rung. Endpoints pinned: factor 1.0 at epoch 1, exactly --lr-min-frac at the final epoch,
monotone in between; 'none' is bit-identical to the frozen behavior."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from token_train import parse_args, validate_args  # noqa: E402
from needle_task.train import lr_factor  # noqa: E402  (token_train schedules through it)


def test_lr_factor_endpoints():
    for E in (2, 25, 200, 240):
        assert lr_factor(1, E, "cosine", 0.05) == 1.0, "epoch 1 must run at the base lr"
        assert abs(lr_factor(E, E, "cosine", 0.05) - 0.05) < 1e-12, "final epoch must be min-frac"
        seq = [lr_factor(e, E, "cosine", 0.05) for e in range(1, E + 1)]
        assert all(a >= b - 1e-12 for a, b in zip(seq, seq[1:])), "cosine must be monotone"
    assert all(lr_factor(e, 200, "none", 0.05) == 1.0 for e in (1, 100, 200)), "'none' is frozen"
    assert lr_factor(1, 1, "cosine", 0.05) == 1.0, "a 1-epoch run has no schedule to apply"
    print("lr_factor: endpoints pinned (1.0 -> min-frac), monotone, 'none' frozen")


def test_lr_decay_guard():
    saved, sys.argv = sys.argv, ["t", "--task", "khop", "--lr-decay", "cosine",
                                 "--lr-min-frac", "1.5"]
    try:
        try:
            validate_args(parse_args())
            raise AssertionError("lr-min-frac > 1 must refuse")
        except ValueError:
            pass
    finally:
        sys.argv = saved
    print("guard ok (--lr-min-frac bounds)")


if __name__ == "__main__":
    test_lr_factor_endpoints()
    test_lr_decay_guard()
