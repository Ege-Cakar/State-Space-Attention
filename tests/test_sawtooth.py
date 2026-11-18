"""SawtoothAnneal (--anneal-restarts): legacy bit-compat at 0 restarts; the floor branch fires
a tooth on the first hard epoch; the ratio branch waits out its patience; gate-pass fires
nothing; the soft cap and the tooth count both bound the teeth."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from token_train import SawtoothAnneal  # noqa: E402


def drive(saw, epochs, soft_exact, hard_exact):
    """Run the controller like the trainer does; returns (progs, teeth_fired_at)."""
    progs, fired = [], []
    for ep in range(1, epochs + 1):
        progs.append(saw.point(ep))
        soft = soft_exact(ep) if progs[-1] is not None else None
        if saw.observe(ep, soft, hard_exact(ep)) is not None:
            fired.append(ep)
    return progs, fired


def test_zero_restarts_is_legacy():
    saw = SawtoothAnneal(6, 20, restarts=0)
    progs, fired = drive(saw, 20, lambda e: 0.0, lambda e: 0.0)
    assert fired == []
    assert progs[:6] == [e / 6 for e in range(1, 7)] and all(p is None for p in progs[6:])


def test_floor_fires_immediately_and_tooth_ramps_to_one():
    saw = SawtoothAnneal(6, 40, restarts=2, restart_epochs=4, floor=0.05)
    progs, fired = drive(saw, 20, lambda e: 0.01, lambda e: 0.0)
    assert fired[0] == 7, "floor breach fires on the FIRST hard epoch after the ramp"
    tooth = progs[7:11]                                        # epochs 8..11
    assert all(p is not None for p in tooth) and abs(tooth[-1] - 1.0) < 1e-9
    assert tooth[0] > 0.5 and tooth == sorted(tooth), "tooth restarts above midpoint and decays"
    assert len(fired) == 2 and saw.restarts_left == 0


def test_ratio_waits_for_patience_then_fires():
    saw = SawtoothAnneal(6, 40, restarts=1, restart_epochs=4, ratio=0.8, floor=0.05, patience=3)
    progs, fired = drive(saw, 16, lambda e: 0.9, lambda e: 0.3)   # soft learned, hard lost it
    assert fired == [9], "3 hard epochs (7,8,9) below ratio x soft, then the tooth"


def test_gate_pass_never_fires():
    saw = SawtoothAnneal(6, 40, restarts=2, restart_epochs=4)
    _, fired = drive(saw, 20, lambda e: 0.9, lambda e: 0.85)
    assert fired == []


def test_soft_cap_bounds_teeth():
    # 6 initial + one 4-epoch tooth = 10 = cap (0.25 x 40); a second tooth would breach it
    saw = SawtoothAnneal(6, 40, restarts=5, restart_epochs=4, floor=0.05, soft_cap=0.25)
    _, fired = drive(saw, 30, lambda e: 0.01, lambda e: 0.0)
    assert len(fired) == 1 and saw.soft_seen == 10


if __name__ == "__main__":
    test_zero_restarts_is_legacy()
    test_floor_fires_immediately_and_tooth_ramps_to_one()
    test_ratio_waits_for_patience_then_fires()
    test_gate_pass_never_fires()
    test_soft_cap_bounds_teeth()
    print("test_sawtooth ok")
