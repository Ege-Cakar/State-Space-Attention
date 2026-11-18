"""s_niah (RULER S-NIAH at a controlled depth): needle placement/metadata and the E-curriculum."""

import math
import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from needle_task.config import DataConfig, max_example_len
from needle_task.data import FILLER, CharTokenizer, NeedleDataset, generate_example


def s_cfg(**kw):
    """key_length != value_length on purpose: it separates the key/value spans (a transposed
    answer_span would pass at 2/2) and makes max_example_len differ from the copy fallback."""
    base = dict(task="s_niah", haystack="filler", train_examples=32, context_length=256,
                key_length=3, value_length=2, seed=17)
    return DataConfig(**{**base, **kw})


def test_s_niah_generator():
    """Pinned depths put the needle at exactly round(d * (ctx - kl - vl)) with the context
    otherwise untouched, and (0, 1) covers every quartile. Spans map key+value / value through
    the dataset, the sequence saturates max_example_len at fixed ctx (that bound is what the
    E-curriculum ladders) and stays under it for a ranged ctx, examples are seed-reproducible,
    and answer_start does not move with depth (so generation groups stay whole-batch)."""
    ctx, kl, vl = 256, 3, 2
    span = ctx - kl - vl
    answer_starts, needles = set(), set()
    for depth in (0.0, 0.25, 0.5, 1.0):
        cfg = s_cfg(s_niah_depth=depth)
        ds = NeedleDataset(cfg, "train", CharTokenizer(cfg))
        for i in range(50):
            ex = generate_example(cfg, random.Random(cfg.seed + i))
            start = round(depth * span)
            assert len(ex.context) == ctx and ex.positions == (start,)
            assert len(ex.query) == kl and len(ex.answer) == vl
            assert ex.needles == (ex.query + ex.answer,) == (ex.context[start: start + kl + vl],)
            assert ex.context.count(FILLER) == span            # the needle REPLACED filler; nothing grew
            assert ex.sequence == f"^{ex.context}?{ex.query}={ex.answer}$"
            assert len(ex.sequence) == max_example_len(cfg)     # tight at a fixed context length
            assert ds[i]["needle_spans"] == ((start + 1, kl + vl),)
            assert ds[i]["answer_spans"] == ((start + 1 + kl, vl),)
            answer_starts.add(ex.answer_start)
            needles.add((i, ex.needles[0]))
    assert answer_starts == {ctx + kl + 3}, "answer_start must not depend on the depth"
    assert len(needles) == 50, "a fixed depth must draw the same needle at the same seed"

    rcfg = s_cfg(s_niah_depth=(0.0, 1.0))
    quartiles = set()
    for i in range(200):
        ex = generate_example(rcfg, random.Random(rcfg.seed + i))
        start, = ex.positions
        assert 0 <= start <= span and ex.context[start: start + kl + vl] == ex.needles[0]
        quartiles.add(min(int(4 * start / span), 3))
    assert quartiles == {0, 1, 2, 3}, f"a uniform depth range must reach every quartile: {quartiles}"

    vcfg = s_cfg(context_length=(64, 256), s_niah_depth=(0.0, 1.0))
    lens = {len(generate_example(vcfg, random.Random(vcfg.seed + i)).sequence) for i in range(50)}
    assert len(lens) > 1 and max(lens) <= max_example_len(vcfg), "ranged ctx must stay within the budget"
    seqs = lambda: [generate_example(rcfg, random.Random(rcfg.seed + i)).sequence for i in range(16)]
    assert seqs() == seqs()


def test_s_niah_curriculum():
    """Curriculum.for_evictions on s_niah ladders CONTEXT_LENGTH (it is context-driven, so the
    floor is the chunk) by worst-case eviction budget E = max(ceil(max_example_len / C) - w - M, 0).
    Brute-force reference (test_data.test_eviction_curriculum's method): every rung's stage is the
    LARGEST feasible context, rungs below the floor drop, granularity-collapsed rungs deduplicate,
    and the target is the final stage. The max_example_len value is pinned because a missing s_niah
    branch would silently ladder the copy fallback's length instead."""
    from needle_task.train import Curriculum
    cfg = s_cfg(context_length=1024)
    C, M, w, floor, target = 8, 4, 1, 8, 1024
    assert max_example_len(cfg) == 1033                       # ctx + kl + vl + len("^?=$"); fallback gives 1032
    E = lambda v: max(math.ceil(max_example_len(replace(cfg, context_length=v)) / C) - w - M, 0)
    cur = Curriculum.for_evictions(cfg, C, M, w, 0.8, 40)
    vals = [s["context_length"] for s in cur.stages]

    rungs, e = [], 0
    while e < E(target):                                      # 0, 1, 2, 4, ... strictly below E_target
        rungs.append(e); e = max(2 * e, 1)
    ref = []
    for r in rungs:
        fits = [v for v in range(floor, target + 1) if E(v) <= r]
        if fits:                                              # rung below the floor: dropped
            ref.append(max(fits))
    ref.append(target)
    ref = [v for i, v in enumerate(ref) if i == 0 or v != ref[i - 1]]
    assert vals == ref, f"ladder {vals} != brute-force reference {ref}"
    assert all(a < b for a, b in zip(vals, vals[1:])), "context must strictly increase"
    assert E(vals[0]) == 0 and vals[-1] == target and len(vals) >= 3
    assert all(s["task"] == "s_niah" and set(s) == {"task", "context_length"} for s in cur.stages)
    assert cur.lens == vals
    for cur.stage in range(len(cur.stages)):
        assert cur.is_task_stage, "s_niah stages gate on the task metric"


if __name__ == "__main__":
    test_s_niah_generator()
    test_s_niah_curriculum()
    print("s_niah depth placement + span mapping + eviction curriculum ok")
