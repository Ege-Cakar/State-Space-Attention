"""Determinism and associative-recall metadata regressions."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from needle_task.config import DataConfig
from needle_task.data import CharTokenizer, NeedleDataset, generate_example
import random


def assoc_cfg(seed=17):
    return DataConfig(task="assoc_recall", haystack="filler", train_examples=32,
                      num_pairs=16, num_triggered=4, pair_gap=(0, 8), seed=seed)


def test_seed_is_process_stable():
    code = """import json, random
from needle_task.config import DataConfig
from needle_task.data import generate_example
c=DataConfig(task='assoc_recall',haystack='filler',num_pairs=16,num_triggered=4,pair_gap=(0,8),seed=17)
print(json.dumps([generate_example(c, random.Random(c.seed+i)).sequence for i in range(16)]))"""
    outputs = []
    for hash_seed in ("1", "987654"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        outputs.append(subprocess.check_output([sys.executable, "-c", code], env=env, text=True))
    assert outputs[0] == outputs[1]


def test_assoc_gaps_and_answer_mapping():
    cfg = assoc_cfg(); tok = CharTokenizer(cfg); seen = set()
    pair = re.compile(r"[a-j]{2}[0-9]{2}")
    for i in range(64):
        ex = generate_example(cfg, random.Random(cfg.seed + i))
        matches = list(pair.finditer(ex.context))
        assert len(matches) == cfg.num_pairs
        gaps = [matches[0].start()] + [b.start() - a.end() for a, b in zip(matches, matches[1:])] + \
               [len(ex.context) - matches[-1].end()]
        assert all(0 <= gap <= 8 for gap in gaps)
        seen.update(gaps)
    assert len(seen) > 1, "gaps were not sampled"

    item = NeedleDataset(cfg, "train", tok)[0]
    (entry_start, entry_len), = item["needle_spans"]
    (value_start, value_len), = item["answer_spans"]
    assert entry_len == cfg.key_length + cfg.value_length
    assert (value_start, value_len) == (entry_start + cfg.key_length, cfg.value_length)


def test_fresh_data_refresh():
    """--fresh-data mechanics, string-level: refresh(e) is deterministic in the epoch, actually
    changes every example between epochs, and is train-only (val/test must stay fixed)."""
    cfg = assoc_cfg(); tok = CharTokenizer(cfg)
    train = NeedleDataset(cfg, "train", tok)
    seqs = lambda: {train[i]["sequence"] for i in range(len(train))}
    train.refresh(1); ep1 = seqs()
    train.refresh(2); ep2 = seqs()
    assert not ep1 & ep2, "consecutive fresh epochs shared an example"
    train.refresh(1); assert seqs() == ep1, "refresh is not deterministic in the epoch"
    try:
        NeedleDataset(cfg, "val", tok).refresh(1)
        raise AssertionError("refresh must reject non-train splits")
    except ValueError:
        pass


def test_fresh_data_never_regenerates_heldout():
    """Leakage guard: examples are pure functions of (config, integer seed), so a train/val
    collision is exactly a seed collision under the same config. Fresh train seeds must stay
    strictly above every val/test seed range, for every curriculum stage shift (7919 * stage)
    and every epoch >= 1, at the sweep's real scale (32768 examples/epoch). A naive 0-based
    hop fails this around epoch 30, silently training on the val set."""
    from needle_task.config import split_sizes
    from needle_task.data import FRESH_BASE
    cfg = assoc_cfg()
    n = 32_768
    sizes = split_sizes(n, cfg.split_ratios)
    min_fresh = cfg.seed + FRESH_BASE + 1 * n                 # stage shift >= 0, epochs count from 1
    max_fixed = max(cfg.seed + 7919 * stage + off + sz - 1
                    for stage in range(16)
                    for off, sz in ((1_000_003, sizes["val"]), (2_000_003, sizes["test"])))
    assert min_fresh > max_fixed


def test_fresh_data_through_loader():
    """The trainers mutate the LIVE dataset behind the DataLoader (num_workers=0), so the hop
    must take effect on the very next batch: first batch changes across refreshes and
    reproduces for the same epoch."""
    from functools import partial
    from torch.utils.data import DataLoader
    from needle_task.data import collate_examples
    cfg = assoc_cfg(); tok = CharTokenizer(cfg)
    ds = NeedleDataset(cfg, "train", tok)
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=partial(collate_examples, pad_id=tok.pad_id))
    first = lambda: next(iter(loader))["sequences"]
    ds.refresh(1); b1 = first()
    ds.refresh(2); assert first() != b1
    ds.refresh(1); assert first() == b1


def alias_cfg(seed=17, **kw):
    base = dict(task="alias_chain", haystack="filler", train_examples=32, num_pairs=8,
                num_triggered=2, key_length=3, value_length=2, chain_length=3, hop_gap=(2, 6),
                pair_gap=(0, 8), query_predictability=1.0, seed=seed)
    return DataConfig(**{**base, **kw})


def parse_alias(context, kl):
    """Recover the ground truth from raw text: islands (non-filler runs) are statements; a
    digit tail marks a root. Returns (bindings lhs->rhs_or_value, roots {name: value},
    island starts {name: pos})."""
    bindings, roots, starts = {}, {}, {}
    i = 0
    while i < len(context):
        if context[i] == "x":
            i += 1; continue
        j = i
        while j < len(context) and context[j] != "x":
            j += 1
        island = context[i:j]
        lhs, tail = island[:kl], island[kl:]
        assert lhs not in bindings, "a name was bound twice"
        bindings[lhs] = tail
        starts[lhs] = i
        if tail.isdigit():
            roots[lhs] = tail
        i = j
    return bindings, roots, starts


def resolve_alias(bindings, name):
    hops = 0
    while not bindings[name].isdigit():
        name = bindings[name]; hops += 1
        assert hops < 100, "cycle in alias bindings"
    return bindings[name], name, hops


def chain_names(bindings, root):
    """Walk root -> final via the reverse map, returning names in binding order."""
    back = {v: k for k, v in bindings.items() if not v.isdigit()}
    names = [root]
    while names[-1] in back:
        names.append(back[names[-1]])
    return names


def test_alias_chain_structure():
    """Ground truth survives a parse-back from raw text, in BOTH query modes: value (RULER-VT:
    query a distinct root value, answer = every chain name in binding order) and name (query
    the final name, answer = the root value). Eligibility is exactly 'root name starts with
    the trigger', needles are the queried chain root-first, and answer_spans maps each answer
    token run to its source (name LHS spans / the root value span)."""
    for mode in ("value", "name"):
        cfg = alias_cfg(alias_query=mode); tok = CharTokenizer(cfg)
        for i in range(150):
            ex = generate_example(cfg, random.Random(cfg.seed + i))
            bindings, roots, starts = parse_alias(ex.context, cfg.key_length)
            assert len(bindings) == 8 * 3 and len(roots) == 8
            assert len(set(roots.values())) == 8               # root values distinct across chains
            if mode == "value":
                root = next(r for r, v in roots.items() if v == ex.query)
                assert ex.answer == "".join(chain_names(bindings, root))
            else:
                value, root, hops = resolve_alias(bindings, ex.query)
                assert value == ex.answer and hops == 2        # chain_length 3 = root + 2 rebinds
            assert root.startswith(cfg.trigger_token)          # qp=1: queried chain is eligible
            assert sum(r.startswith(cfg.trigger_token) for r in roots) == 2
            for name in bindings:                              # non-root names never carry the trigger
                if name not in roots:
                    assert not name.startswith(cfg.trigger_token)
            assert ex.needles[0][:cfg.key_length] == root      # needles = queried chain, root first
            assert len(ex.needles) == 3 and list(ex.positions) == sorted(ex.positions)
            assert ex.context[ex.positions[0]: ex.positions[0] + len(ex.needles[0])] == ex.needles[0]

        item = NeedleDataset(cfg, "train", tok)[0]
        ex0 = generate_example(cfg, random.Random(cfg.seed + 0))
        if mode == "value":
            kl = cfg.key_length
            assert len(item["answer_spans"]) == 3
            for j, (ps, pl) in enumerate(item["answer_spans"]):
                assert pl == kl and ex0.sequence[ps: ps + kl] == ex0.answer[j * kl: (j + 1) * kl]
        else:
            (vs, vl), = item["answer_spans"]
            assert ex0.sequence[vs: vs + vl] == ex0.answer, "answer_spans must map to the ROOT value"


def test_alias_hop_spacing():
    """Consecutive links of ELIGIBLE chains must sit farther apart than the window (w*C = 8
    tokens at the intended C=8/w=1), for every eligible chain, across seeds — the binding hop
    must cross memory, and the queried chain's last link must not be window-servable."""
    cfg = alias_cfg()
    for i in range(200):
        ex = generate_example(cfg, random.Random(cfg.seed + i))
        bindings, roots, starts = parse_alias(ex.context, cfg.key_length)
        back = {v: k for k, v in bindings.items() if not v.isdigit()}   # rhs -> lhs (next link)
        for root in (r for r in roots if r.startswith(cfg.trigger_token)):
            name = root
            while name in back:
                nxt = back[name]
                gap = starts[nxt] - (starts[name] + len(name + bindings[name]))
                assert gap > 8, f"eligible hop only {gap} tokens after its predecessor"
                name = nxt
        last = chain_names(bindings, ex.needles[0][:cfg.key_length])[-1]
        assert len(ex.context) - (starts[last] + len(last + bindings[last])) > 8


def test_alias_generation_never_fails():
    """Generation must be TOTAL: configs where every hop_gap draw is unschedulable (B=3, K=2,
    l=2, qmt=2 — both eligible last links need slot <= 3, forcing both firsts into slot 0)
    must relax hop/qmt with a warning instead of raising, and the example must still parse
    with a correct answer. Plus a mini sweep: no (B, K, l) cell may ever raise."""
    import warnings as W
    cfg = DataConfig(task="alias_chain", haystack="filler", num_pairs=3, num_triggered=2,
                     chain_length=2, key_length=2, value_length=2, hop_gap=(2, 6),
                     pair_gap=(0, 4), seed=0)
    with W.catch_warnings(record=True) as caught:
        W.simplefilter("always")
        for i in range(200):
            ex = generate_example(cfg, random.Random(i))
            bindings, roots, starts = parse_alias(ex.context, cfg.key_length)
            root = next(r for r, v in roots.items() if v == ex.query)
            assert ex.answer == "".join(chain_names(bindings, root))
    assert any("relaxed" in str(w.message) for w in caught), "expected a relaxation warning"
    with W.catch_warnings():
        W.simplefilter("ignore")                              # sweep may relax; only raising is a failure
        for B in (2, 3, 4, 5):
            for K in (1, 2):
                for ell in (2, 3):
                    scfg = DataConfig(task="alias_chain", haystack="filler", num_pairs=B,
                                      num_triggered=K, chain_length=ell, key_length=2,
                                      value_length=2, hop_gap=(2, 6), pair_gap=(0, 4), seed=0)
                    for i in range(50):
                        generate_example(scfg, random.Random(i))


def test_alias_determinism():
    cfg = alias_cfg()
    a = [generate_example(cfg, random.Random(cfg.seed + i)).sequence for i in range(16)]
    b = [generate_example(cfg, random.Random(cfg.seed + i)).sequence for i in range(16)]
    assert a == b


def parse_alias_noise(context, kl, vl, mk):
    """Marker-anchored parse for noise mode: every complete marker occurrence starts a
    statement; fixed lengths split lhs/tail; digit tail = root, letter tail = rebind."""
    bindings, roots, starts = {}, {}, {}
    i = 0
    while i < len(context):
        if context.startswith(mk, i):
            lhs = context[i + len(mk): i + len(mk) + kl]
            tail = context[i + len(mk) + kl: i + len(mk) + kl + vl]
            if tail.isdigit():
                bindings[lhs], roots[lhs], starts[lhs] = tail, tail, i
                i += len(mk) + kl + vl
            else:
                rhs = context[i + len(mk) + kl: i + len(mk) + 2 * kl]
                bindings[lhs], starts[lhs] = rhs, i
                i += len(mk) + 2 * kl
        else:
            i += 1
    return bindings, roots, starts


def test_alias_noise_mode():
    """Marker-v2: each statement starts with three ordinary noise tokens in a reserved order.
    The individual tokens still occur in gaps, the full trigram occurs only at statements,
    parse-back is exact, and answer metadata remains marker-aware."""
    for mk in ("abc", "def"):
        cfg = alias_cfg(haystack="noise_text", alias_marker=mk)
        tok = CharTokenizer(cfg)
        assert tok.vocab_size == CharTokenizer(DataConfig()).vocab_size, "marker must not extend the vocabulary"
        noise_seen = set()
        for i in range(120):
            ex = generate_example(cfg, random.Random(cfg.seed + i))
            bindings, roots, starts = parse_alias_noise(ex.context, cfg.key_length,
                                                        cfg.value_length, mk)
            assert len(bindings) == 8 * 3 and len(roots) == 8, "marker collided with noise"
            occurrences = [j for j in range(len(ex.context) - len(mk) + 1)
                           if ex.context.startswith(mk, j)]
            assert occurrences == sorted(starts.values()), "marker sequence occurred outside a statement"
            occupied = set()
            for lhs, start in starts.items():
                occupied.update(range(start, start + len(mk) + cfg.key_length + len(bindings[lhs])))
            noise_seen.update(c for j, c in enumerate(ex.context) if j not in occupied)
            root = next(r for r, v in roots.items() if v == ex.query)
            assert ex.answer == "".join(chain_names(bindings, root))
            assert root.startswith(cfg.trigger_token)
            back = {v: k for k, v in bindings.items() if not v.isdigit()}
            for r in (r for r in roots if r.startswith(cfg.trigger_token)):
                name = r
                while name in back:
                    nxt = back[name]
                    end = starts[name] + len(mk) + len(name + bindings[name])
                    assert starts[nxt] - end > 8, "eligible hop within window reach"
                    name = nxt
            assert ex.needles[0] == mk + root + roots[root]    # needles carry the marker
        assert set(mk) <= noise_seen, "each marker token must also occur in unmarked noise"
        item = NeedleDataset(cfg, "train", tok)[0]
        ex0 = generate_example(cfg, random.Random(cfg.seed + 0))
        for j, (ps, pl) in enumerate(item["answer_spans"]):
            assert ex0.sequence[ps: ps + pl] == ex0.answer[j * pl: (j + 1) * pl]
        a = [generate_example(cfg, random.Random(cfg.seed + i)).sequence for i in range(8)]
        b = [generate_example(cfg, random.Random(cfg.seed + i)).sequence for i in range(8)]
        assert a == b
    for bad in ("x", "var"):
        try:
            generate_example(alias_cfg(haystack="noise_text", alias_marker=bad), random.Random(0))
        except ValueError as e:
            assert "noise alphabet" in str(e)
        else:
            assert False, "markers must be three in-noise letters"
    for ell in (3, 4):                                        # actual first curriculum stage
        cfg = alias_cfg(haystack="noise_text", alias_marker="abc", num_pairs=2,
                        num_triggered=2, chain_length=ell)
        for i in range(20):
            ex = generate_example(cfg, random.Random(cfg.seed + i))
            bindings, roots, _ = parse_alias_noise(ex.context, cfg.key_length, cfg.value_length, "abc")
            assert len(bindings) == 2 * ell and len(roots) == 2


def test_lm_text_task(tmp_path="/tmp"):
    """lm_text: corpus parsing (<|endoftext|> docs, short fragments dropped), truncation to
    context_length, full-coverage answer mask, printable-ASCII tokenizer with unk fallback."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("<|endoftext|>".join(["A kid played with a ball in the park all day long. " * 3,
                                      "short", "The cat sat on the mat and looked at the stars. " * 3]))
        path = f.name
    cfg = DataConfig(task="lm_text", text_path=path, context_length=64, train_examples=8)
    tok = CharTokenizer(cfg)
    ex = generate_example(cfg, random.Random(3))
    assert len(ex.sequence) <= 64 and ex.answer_start == 1 and ex.answer_end == len(ex.sequence)
    assert ex.needles == () and ex.positions == ()
    assert tok.encode("café")[-1] == tok.stoi[" "], "unknown chars must fall back to space"
    item = NeedleDataset(cfg, "train", tok)[0]
    assert bool(item["answer_mask"][0]) is False and bool(item["answer_mask"][1:].all())
    from needle_task.data import _LM_CORPUS
    assert all(len(s) >= 64 for s in _LM_CORPUS[path]), "short fragments must be dropped"


def test_lm_vt_doc_split():
    """lm_vt train/val/test draw from DOC-DISJOINT corpus partitions: pools are disjoint
    with mod-10 sizes, the split parameter actually changes which documents examples use,
    and a too-small corpus fails loudly instead of silently leaking."""
    import tempfile
    from needle_task.data import _lm_vt_docs
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("<|endoftext|>".join(
            [f"Story number {i:03d} about a fox who ran through the forest every day. " * 4
             for i in range(40)]))
        path = f.name
    tr, va, te = (_lm_vt_docs(path, s) for s in ("train", "val", "test"))
    assert len(tr) == 32 and len(va) == 4 and len(te) == 4
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    cfg = DataConfig(task="lm_vt", text_path=path, context_length=768, num_pairs=4,
                     num_triggered=2, key_length=3, value_length=2, chain_length=3,
                     train_examples=8, seed=5)
    diff = sum(generate_example(cfg, random.Random(i), "train").context
               != generate_example(cfg, random.Random(i), "val").context for i in range(10))
    assert diff >= 9, "same rng, different split must draw from different doc pools"
    # language phase (lm_text + lm_split_docs) also honors the split: train docs disjoint from val
    lc = DataConfig(task="lm_text", text_path=path, context_length=256, lm_split_docs=True)
    tr_docs = {generate_example(lc, random.Random(i), "train").context[:60] for i in range(30)}
    va_docs = {generate_example(lc, random.Random(i), "val").context[:60] for i in range(30)}
    assert tr_docs and va_docs and not (tr_docs & va_docs), "lm language phase must not leak val docs"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("<|endoftext|>".join([f"A tiny corpus doc number {i} padded out to length. " * 3
                                      for i in range(5)]))
        small = f.name
    try:
        _lm_vt_docs(small, "val")
        assert False, "must refuse doc-disjoint splits on a <10-doc corpus"
    except ValueError:
        pass


def test_lm_vt_two_phase_curriculum():
    """lm_vt runs a two-phase curriculum: language (lm_text, scale context
    from capacity to target) then task (lm_vt at full context, scale num_pairs). Every stage
    is a valid override dict, the phase boundary is where is_task_stage flips, and single-
    phase tasks (assoc) are unchanged (one override key per stage, no task switch)."""
    from needle_task.train import Curriculum
    cfg = DataConfig(task="lm_vt", text_path="/dev/null", context_length=1024, num_pairs=6,
                     num_triggered=2, key_length=3, value_length=2, chain_length=3)
    cur = Curriculum.for_task(cfg, 8, 30, 1, 0.9, 3)          # chunk 8, M 30, w 1
    langs = [s for s in cur.stages if s["task"] == "lm_text"]
    tasks = [s for s in cur.stages if s["task"] == "lm_vt"]
    assert [s["context_length"] for s in langs] == [256, 512, 1024], "language phase scales context"
    assert all(s["lm_split_docs"] for s in langs), "language phase must draw the train partition, not full corpus"
    assert [s["num_pairs"] for s in tasks] == [2, 4, 6], "task phase scales chains at full ctx"
    assert all(s["context_length"] == 1024 for s in tasks), "task phase is full context"
    flips = [i for i in range(1, len(cur.stages)) if cur.stages[i]["task"] != cur.stages[i - 1]["task"]]
    assert flips == [len(langs)], "exactly one language->task boundary"
    cur.stage = 0; assert not cur.is_task_stage
    cur.stage = len(langs); assert cur.is_task_stage and cur.final is (len(tasks) == 1)
    # single-phase regression (bbmatch pilot, 2026-07-23): stages carry their (no-op) task tag,
    # and EVERY single-phase stage is a task stage — the untagged form made is_task_stage False
    # everywhere, zeroing retention metrics and reducing stage gates to the force-cap.
    a = Curriculum.for_task(DataConfig(task="assoc_recall", num_pairs=64, num_triggered=4),
                            8, 8, 1, 0.9, 20)
    assert all(set(s) == {"task", "num_pairs"} and s["task"] == "assoc_recall" for s in a.stages)
    assert a.lens[-1] == 64
    for a.stage in range(len(a.stages)):
        assert a.is_task_stage, "single-phase curriculum stages must gate on the task metric"
    t = Curriculum.for_task(DataConfig(task="lm_text", text_path="/dev/null", context_length=512),
                            8, 30, 1, 0.9, 3)
    for t.stage in range(len(t.stages)):
        assert not t.is_task_stage, "plain lm_text stages are language stages (ppl, no retention)"


def test_lm_vt_task():
    """lm_vt: RULER-format statements spliced into real documents parse back to the ground
    truth (query resolves through the chains to the answer, both query modes), eligible-chain
    links sit beyond the window in characters, the queried chain trails the doc end, and
    answer_spans map answer tokens to their source statements."""
    import re
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("<|endoftext|>".join(
            [f"Once there was a kid number {i} who played in the park with a red ball. " * 6
             for i in range(6)]))
        path = f.name
    stmt = re.compile(r"VAR ([a-z]+) = (VAR ([a-z]+)|(\d+)) \. ")
    for mode in ("value", "name"):
        cfg = DataConfig(task="lm_vt", text_path=path, context_length=768, num_pairs=4,
                         num_triggered=2, key_length=3, value_length=2, chain_length=3,
                         alias_query=mode, train_examples=8, seed=5)
        tok = CharTokenizer(cfg)
        for i in range(60):
            ex = generate_example(cfg, random.Random(cfg.seed + i))
            ms = list(stmt.finditer(ex.context))
            assert len(ms) == 4 * 3, "every spliced statement must parse"
            bindings = {m.group(1): (m.group(3) or m.group(4)) for m in ms}
            roots = {k: v for k, v in bindings.items() if v.isdigit()}
            back = {v: k for k, v in bindings.items() if not v.isdigit()}
            starts = {m.group(1): m.start() for m in ms}
            if mode == "value":
                root = next(k for k, v in roots.items() if v == ex.query)
                names = [root]
                while names[-1] in back:
                    names.append(back[names[-1]])
                assert ex.answer == "".join(names)
            else:
                name = ex.query
                while not bindings[name].isdigit():
                    name = bindings[name]
                assert ex.answer == bindings[name] and name.startswith(cfg.trigger_token)
            for k, v in bindings.items():                      # eligible hops beyond the window
                if not v.isdigit():
                    r = v
                    while not bindings[r].isdigit():
                        r = bindings[r]
                    if r.startswith(cfg.trigger_token):
                        assert starts[k] - starts[v] > 17, "eligible hop within window reach"
            assert ex.needles[0].startswith("VAR ") and len(ex.needles) == 3
            assert ex.context[ex.positions[0]: ex.positions[0] + len(ex.needles[0])] == ex.needles[0]
        item = NeedleDataset(cfg, "train", tok)[0]
        ex0 = generate_example(cfg, random.Random(cfg.seed + 0))
        if mode == "value":
            for j, (ps, pl) in enumerate(item["answer_spans"]):
                assert ex0.context[ps: ps + pl] == ex0.answer[j * pl: (j + 1) * pl]
        else:
            (vs, vl), = item["answer_spans"]
            assert ex0.context[vs: vs + vl] == ex0.answer
    a = [generate_example(cfg, random.Random(cfg.seed + i)).sequence for i in range(8)]
    b = [generate_example(cfg, random.Random(cfg.seed + i)).sequence for i in range(8)]
    assert a == b


def test_eviction_curriculum():
    """Curriculum.for_evictions: stages ladder the task knob by worst-case EVICTION BUDGET
    E = max(ceil(max_example_len / C) - w - M, 0), rungs {0, 1, 2, 4, ...} up to the target's
    E. Against a brute-force reference: every rung's stage is the LARGEST feasible knob and its
    recomputed E fits the rung, knob values strictly increase, infeasible rungs drop, collapsed
    rungs deduplicate, the final stage is the target knob, every stage carries the task tag
    (is_task_stage True, lens displays), and the lm tasks raise (they keep for_task)."""
    import math
    from dataclasses import replace
    from needle_task.config import max_example_len, range_max
    from needle_task.train import Curriculum

    cases = [  # (cfg, chunk, M, w, knob, floor)
        (DataConfig(task="copy", context_length=256, num_needles=2, needle_length=4),
         8, 4, 1, "context_length", 8),                       # floor = chunk
        (DataConfig(task="cued_copy", context_length=384, num_needles=2, needle_length=4),
         8, 4, 1, "context_length", 8),
        (DataConfig(task="assoc_recall", num_pairs=64, num_triggered=4, pair_gap=(0, 8)),
         8, 8, 1, "num_pairs", 4),                            # floor = max(K=4, qmt+1=3)
        (alias_cfg(num_pairs=8), 8, 16, 1, "num_pairs", 3),   # floor = max(K=2, qmt+1=3)
    ]
    for cfg, C, M, w, knob, floor in cases:
        E = lambda v: max(math.ceil(max_example_len(replace(cfg, **{knob: v})) / C) - w - M, 0)
        cur = Curriculum.for_evictions(cfg, C, M, w, 0.8, 40)
        vals = [s[knob] for s in cur.stages]
        target = range_max(getattr(cfg, knob))
        rungs, e = [], 0
        while e < E(target):                                  # the ladder the spec defines
            rungs.append(e); e = max(2 * e, 1)
        pairs = []                                            # brute-force largest feasible knob per rung
        for r in rungs:
            fits = [v for v in range(floor, target + 1) if E(v) <= r]
            if fits:                                          # rung below the floor: dropped
                pairs.append((r, max(fits)))
        for r, v in pairs:                                    # (b) each stage's E fits its rung
            assert E(v) <= r, f"{cfg.task}: E({v})={E(v)} exceeds rung {r}"
        ref = [v for _, v in pairs] + [target]
        ref = [v for i, v in enumerate(ref) if i == 0 or v != ref[i - 1]]
        assert vals == ref, f"{cfg.task}: ladder {vals} != brute-force reference {ref}"
        assert all(a < b for a, b in zip(vals, vals[1:])), f"{cfg.task}: knob must strictly increase"  # (a)
        assert vals[-1] == target and len(vals) >= 3          # (c) + a non-trivial ladder at these configs
        assert all(s["task"] == cfg.task and set(s) == {"task", knob} for s in cur.stages)
        assert cur.lens == vals, "lens must display the E-curriculum stages"
        for cur.stage in range(len(cur.stages)):              # (d) task tag keeps is_task_stage correct
            assert cur.is_task_stage
    for task in ("lm_text", "lm_vt"):                         # (e) lm keeps for_task
        try:
            Curriculum.for_evictions(DataConfig(task=task, text_path="/dev/null", context_length=512),
                                     8, 30, 1, 0.8, 40)
            raise AssertionError(f"{task} must raise")
        except ValueError as err:
            assert "synthetic" in str(err)


def test_attention_distillation_rows_are_causal():
    from experiments.parallel_train import answer_prediction_rows
    mask = torch.tensor([[0, 0, 0, 1, 1, 0], [0, 0, 1, 0, 0, 0]], dtype=torch.bool)
    rows, valid = answer_prediction_rows(mask)
    assert torch.equal(rows[0], torch.tensor([2, 3]))
    assert rows[1, 0] == 1 and torch.equal(valid, torch.tensor([[1, 1], [1, 0]], dtype=torch.bool))
    answer_pos = torch.tensor([[3, 4], [2, 0]])
    assert torch.equal(rows[valid], (answer_pos - 1)[valid])


if __name__ == "__main__":
    test_seed_is_process_stable()
    test_assoc_gaps_and_answer_mapping()
    test_fresh_data_refresh()
    test_fresh_data_never_regenerates_heldout()
    test_fresh_data_through_loader()
    test_alias_chain_structure()
    test_alias_hop_spacing()
    test_alias_generation_never_fails()
    test_alias_determinism()
    test_alias_noise_mode()
    test_lm_text_task()
    test_lm_vt_task()
    test_lm_vt_doc_split()
    test_lm_vt_two_phase_curriculum()
    test_eviction_curriculum()
    test_attention_distillation_rows_are_causal()
    print("data determinism + associative gaps/mapping + fresh-data + alias-chain ok")
