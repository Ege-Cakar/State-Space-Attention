"""--ladder-triggered (2026-09-01): lm_vt all-queryable cells ladder num_pairs AND
num_triggered jointly (4 -> 8 -> ... -> K) instead of cold-starting at full load; default
off is bit-compatible with the banked curricula; the guard rejects partial-trigger cells."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from needle_task.config import DataConfig  # noqa: E402
from needle_task.train import Curriculum  # noqa: E402


def _cfg(pairs, trig):
    return DataConfig(task="lm_vt", context_length=1024, num_pairs=pairs, num_triggered=trig)


def task_stages(cur):
    return [(st["num_pairs"], st.get("num_triggered")) for st in cur.stages if st["task"] == "lm_vt"]


def test_joint_ladder_shape():
    cur = Curriculum.for_task(_cfg(16, 16), 8, 30, 1, 0.9, 5, ladder_triggered=True)
    assert task_stages(cur) == [(4, 4), (8, 8), (16, 16)]
    assert all(st["task"] == "lm_text" for st in cur.stages[:len(cur.stages) - 3])


def test_joint_ladder_k8_opens_at_four():
    """t8p8lad (the 2026-09-04 cap probe): the all-queryable 8-cell gets its only easy stage here."""
    cur = Curriculum.for_task(_cfg(8, 8), 8, 30, 1, 0.9, 40, ladder_triggered=True)
    assert task_stages(cur) == [(4, 4), (8, 8)]


def test_default_is_legacy_cold_start():
    cur = Curriculum.for_task(_cfg(16, 16), 8, 30, 1, 0.9, 5)
    assert task_stages(cur) == [(16, None)], "legacy: one task stage at full load, trigger untouched"


def test_guard_rejects_partial_trigger():
    try:
        Curriculum.for_task(_cfg(16, 4), 8, 30, 1, 0.9, 5, ladder_triggered=True)
    except ValueError:
        return
    raise AssertionError("mismatch must raise")


if __name__ == "__main__":
    test_joint_ladder_shape()
    test_joint_ladder_k8_opens_at_four()
    test_default_is_legacy_cold_start()
    test_guard_rejects_partial_trigger()
    print("test_ladder_triggered ok")
