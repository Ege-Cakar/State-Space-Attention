"""khop (k-hop induction heads, arXiv:2402.09268) and ruler_vt (RULER Variable Tracking,
arXiv:2404.06654 3.2): generator fidelity against independent references, the khop E-curriculum,
both corpus shapes for ruler_vt, and the shared set-answer (multiset) generation scoring."""

import math
import random
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from needle_task.config import DataConfig, max_example_len
from needle_task.data import NOISE, SPLICE_GAP, CharTokenizer, NeedleDataset, generate_example


def k_cfg(**kw):
    """The paper's config where it is pinned: |Sigma| = 4 letters (payload_vocab_size), N = 100
    (context_length). khop_k is ours to sweep; 4 is the DataConfig default."""
    base = dict(task="khop", context_length=100, payload_vocab_size=4, khop_k=4,
                train_examples=32, seed=13)
    return DataConfig(**{**base, **kw})


def ref_khop(s: str, k: int) -> str:
    """Independent reference for the OFFICIAL target function (github.com/chsanford/
    hop-induction-heads, src/tasks.py): from position i, repeat k times "find the last occurrence
    of the current symbol strictly before its own index, then step one position forward"; a step
    with no earlier occurrence emits their DOES_NOT_EXIST_CHAR. Deliberately written from the
    definition, not from _khop_walk (no shared code path)."""
    out = []
    for i in range(len(s)):
        j, dead = i, False
        for _ in range(k):
            p = s[:j].rfind(s[j])
            if p == -1:
                dead = True
                break
            j = p + 1
        out.append("~" if dead else s[j])
    return "".join(out)


def test_khop_matches_reference():
    """Input distribution (uniform over |Sigma| letters, consecutive characters always differ) and
    the k-hop target against the reference above, for 200 examples at each k. Also: k = 0 is the
    identity, position 0 can never hop, the answer mask covers EXACTLY one position per context
    character (the ported per-position supervision), spans map each answer token to its source
    char, max_example_len is tight, and a seed reproduces the example."""
    alphabet = set(NOISE[:4])
    for k in (1, 2, 4):
        cfg = k_cfg(khop_k=k)
        for i in range(200):
            ex = generate_example(cfg, random.Random(cfg.seed + i))
            assert len(ex.context) == 100 and set(ex.context) <= alphabet
            assert all(a != b for a, b in zip(ex.context, ex.context[1:])), "consecutive chars must differ"
            assert ex.answer == ref_khop(ex.context, k), f"k={k} example {i} diverged"
            assert ex.answer[0] == "~", "position 0 has no earlier occurrence to hop to"
            assert ex.query == str(k) and ex.sequence == f"^{k}{ex.context}?={ex.answer}$"
            assert len(ex.sequence) == max_example_len(cfg), "tight at fixed context_length and k"
    z = generate_example(k_cfg(khop_k=0), random.Random(0))
    assert z.answer == z.context == ref_khop(z.context, 0), "hop_0 is the identity (a copy)"

    cfg = k_cfg(khop_k=2)
    ds = NeedleDataset(cfg, "train", CharTokenizer(cfg))
    for i in (0, 1, 7):
        ex, item = generate_example(cfg, random.Random(cfg.seed + i)), ds[i]
        assert int(item["answer_mask"].sum()) == len(ex.context) == len(ex.answer)
        assert item["answer_spans"] == item["needle_spans"] == tuple(
            (p + 1 + len(ex.query), 1) for p in ex.positions)
        assert len(item["answer_spans"]) == len(ex.answer)
        for j, (start, length) in enumerate(item["answer_spans"]):
            assert length == 1 and 1 + len(ex.query) <= start < 1 + len(ex.query) + len(ex.context)
            assert ex.sequence[start] == ex.answer[j] or ex.answer[j] == "~"   # source char, or a dead walk
    seqs = lambda: [generate_example(cfg, random.Random(cfg.seed + i)).sequence for i in range(16)]
    assert seqs() == seqs()
    rcfg = k_cfg(khop_k=(0, 16))                              # their [min_hops, max_hops] sweep
    ks = {generate_example(rcfg, random.Random(rcfg.seed + i)).query for i in range(300)}
    assert {"0", "16"} <= ks and len(ks) == 17, f"a khop_k range must draw every k: {sorted(ks)}"
    assert max(len(generate_example(rcfg, random.Random(rcfg.seed + i)).sequence)
               for i in range(300)) <= max_example_len(rcfg)
    print(f"khop matches the official target function at k in (1, 2, 4); k range drew {len(ks)} values")


def test_khop_curriculum():
    """Curriculum.for_evictions on khop ladders CONTEXT_LENGTH (khop is context-driven, so the floor
    is the chunk) by worst-case eviction budget E = max(ceil(max_example_len / C) - w - M, 0), against
    the same brute-force reference test_s_niah_curriculum uses. max_example_len is pinned because a
    missing khop branch would silently ladder the copy fallback's length instead."""
    from needle_task.train import Curriculum
    cfg = k_cfg(context_length=1024)
    C, M, w, floor, target = 8, 4, 1, 8, 1024
    assert max_example_len(cfg) == 2053                       # 2*ctx + len("4") + len("^?=$"); fallback: 1032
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
    assert all(s["task"] == "khop" and set(s) == {"task", "context_length"} for s in cur.stages)
    assert cur.lens == vals
    for cur.stage in range(len(cur.stages)):
        assert cur.is_task_stage, "khop stages gate on the task metric"
    print("khop E-curriculum ladder:", vals)


def _corpus(kind: str, n: int = 20) -> str:
    """A fake <|endoftext|>-separated corpus in a temp file, in either TinyStories shape (short
    plain sentences) or WikiText-103 shape (' = Heading = ' sections, newlines, dates, spaced
    punctuation — what experiments/data_prep/prepare_wikitext.py materializes). Nothing in the
    ruler_vt generator is corpus-specific, and running it on both is what proves that."""
    if kind == "tinystories":
        docs = [f"Once there was a kid number {i} who played in the park with a red ball. " * 8
                for i in range(n)]
    else:
        docs = [(f" = Topic {i} = \n\n The subject ( born 19{i:02d} ) was a scholar whose work on "
                 f"formal systems , published in {1900 + i} , remains widely cited . \n\n"
                 f" = = Early life = = \n\n He studied there for {i} years . ") * 3
                for i in range(n)]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("<|endoftext|>".join(docs))
    return f.name


def vt_cfg(text_path: str, **kw):
    """RULER's official VT config: num_chains = 1 (vt_chains), num_hops = 4 (chain_length), so five
    names come back. Char-level sizes: 3-letter names, 2-digit values."""
    base = dict(task="ruler_vt", text_path=text_path, context_length=768, chain_length=4,
                key_length=3, value_length=2, vt_chains=1, train_examples=32, seed=5)
    return DataConfig(**{**base, **kw})


def parse_vt(context: str):
    """Recover the ground truth from raw text: every RULER statement, as (lhs, rhs, start)."""
    import re
    out = []
    for m in re.finditer(r"VAR ([a-z]+) = (VAR ([a-z]+)|(\d+)) \. ", context):
        out.append((m.group(1), m.group(3) or m.group(4), m.start()))
    return out


def test_ruler_vt_generator():
    """Official-config invariants on both corpus shapes: exactly vt_chains chains of num_hops
    bindings after their root, root values distinct, the answer is the QUERIED chain's num_hops + 1
    names in chain order (query = its value), every statement is present in the context, the queried
    chain's links and its distance to the context end respect the splice gap, needle/answer spans map
    to the statements, the sequence fits the context budget, and seeds reproduce examples."""
    for kind in ("tinystories", "wikitext"):
        path = _corpus(kind)
        for chains in (1, 3):                                 # 1 = official; 3 = RULER's distractor knob
            cfg = vt_cfg(path, vt_chains=chains, context_length=768 if chains == 1 else 1024)
            tok = CharTokenizer(cfg)
            hops = cfg.chain_length
            for i in range(60):
                ex = generate_example(cfg, random.Random(cfg.seed + i))
                stmts = parse_vt(ex.context)
                assert len(stmts) == chains * (hops + 1), f"{kind}: {len(stmts)} statements spliced"
                bind = {lhs: rhs for lhs, rhs, _ in stmts}
                start = {lhs: s for lhs, _, s in stmts}
                roots = {lhs: rhs for lhs, rhs in bind.items() if rhs.isdigit()}
                assert len(roots) == chains and len(set(roots.values())) == chains
                assert len(bind) == chains * (hops + 1), "every name must be fresh and distinct"
                root = next(r for r, v in roots.items() if v == ex.query)
                back = {v: k for k, v in bind.items() if not v.isdigit()}
                names = [root]
                while names[-1] in back:
                    names.append(back[names[-1]])
                assert len(names) == hops + 1, f"a chain must be {hops} bindings after its root"
                assert ex.answer == " ".join(names), "answer = chain-order names, space-separated"
                assert len(ex.needles) == hops + 1 and ex.needles[0] == f"VAR {root} = {ex.query} . "
                assert list(ex.positions) == [start[n] for n in names], "needles = the queried chain"
                for s, needle in zip(ex.positions, ex.needles):
                    assert ex.context[s: s + len(needle)] == needle
                for lhs, rhs, _ in stmts:                     # every statement really is in the text
                    body = f"{rhs} . " if rhs.isdigit() else f"VAR {rhs} . "
                    assert f"VAR {lhs} = {body}" in ex.context
                for a, b in zip(range(hops + 1), range(1, hops + 1)):
                    gap = ex.positions[b] - (ex.positions[a] + len(ex.needles[a]))
                    assert gap > SPLICE_GAP, f"hop only {gap} chars after its predecessor"
                tail = len(ex.context) - (ex.positions[-1] + len(ex.needles[-1]))
                assert tail > SPLICE_GAP, f"queried chain ends {tail} chars from the query"
                assert ex.sequence == ex.context + "?" + ex.query + "=" + ex.answer + "$"
                assert len(ex.sequence) <= max_example_len(cfg) == cfg.context_length

            item = NeedleDataset(cfg, "train", tok)[0]
            ex0 = generate_example(cfg, random.Random(cfg.seed))
            assert item["needle_spans"] == tuple((s, len(n)) for s, n in zip(ex0.positions, ex0.needles))
            off = 0
            for start, length in item["answer_spans"]:        # answer maps char for char, separators too
                assert ex0.context[start: start + length] == ex0.answer[off: off + length]
                off += length
            assert off == len(ex0.answer)
            seqs = lambda: [generate_example(cfg, random.Random(cfg.seed + i)).sequence for i in range(8)]
            assert seqs() == seqs()
        print(f"ruler_vt ok on a {kind}-shaped corpus (1 and 3 chains)")


def test_ruler_vt_curriculum():
    """ruler_vt is an lm-family task, so it takes lm_vt's TWO-PHASE for_task curriculum (language
    first, then the task at full context) and the E-curriculum refuses it — a context-length ladder
    is infeasible because the fixed statement injection cannot fit short stages. Phase 2 scales
    vt_chains (RULER's distractor knob) instead of lm_vt's num_pairs, and lm_vt's own shape is
    untouched."""
    from needle_task.train import Curriculum
    cfg = DataConfig(task="ruler_vt", text_path="/dev/null", context_length=1024, chain_length=4,
                     key_length=3, value_length=2, vt_chains=4)
    cur = Curriculum.for_task(cfg, 8, 30, 1, 0.9, 3)          # chunk 8, M 30, w 1 -> cap 256
    langs = [s for s in cur.stages if s["task"] == "lm_text"]
    tasks = [s for s in cur.stages if s["task"] == "ruler_vt"]
    assert [s["context_length"] for s in langs] == [256, 512, 1024], "language phase scales context"
    assert all(s["lm_split_docs"] for s in langs), "language phase draws the train partition only"
    assert [s["vt_chains"] for s in tasks] == [1, 2, 4], "task phase scales chains from the official 1"
    assert all(s["context_length"] == 1024 for s in tasks), "task phase is full context"
    assert cur.lens == [256, 512, 1024, 1, 2, 4] and "-> vt chains [1, 2, 4]" in cur.summary
    for cur.stage in range(len(cur.stages)):
        assert cur.is_task_stage == (cur.stage >= len(langs))
    one = Curriculum.for_task(replace(cfg, vt_chains=1), 8, 30, 1, 0.9, 3)
    assert [s["vt_chains"] for s in one.stages if s["task"] == "ruler_vt"] == [1], "official config: one stage"
    try:
        Curriculum.for_evictions(cfg, 8, 30, 1, 0.8, 40)
        raise AssertionError("ruler_vt must keep for_task")
    except ValueError as err:
        assert "synthetic" in str(err)
    lm = Curriculum.for_task(DataConfig(task="lm_vt", text_path="/dev/null", context_length=1024,
                                        num_pairs=6, num_triggered=2, chain_length=3), 8, 30, 1, 0.9, 3)
    assert [s["num_pairs"] for s in lm.stages if s["task"] == "lm_vt"] == [2, 4, 6], "lm_vt shape unchanged"
    assert lm.summary == "language ctx [256, 512, 1024] -> vt chains [2, 4, 6]"
    print("ruler_vt two-phase curriculum:", cur.summary)


class _Scripted:
    """Stand-in for evaluate_generation's model: each decode step returns logits whose last-position
    argmax is the next character of `text`. One instance per generation pass."""

    def __init__(self, text: str, tok: CharTokenizer):
        self.ids, self.step, self.vocab = tok.encode(text), 0, tok.vocab_size

    def eval(self):
        return self

    def __call__(self, input_ids):
        out = torch.zeros(input_ids.size(0), input_ids.size(1), self.vocab)
        out[:, -1, self.ids[self.step]] = 1.0
        self.step += 1
        return out


def test_set_answer_scoring():
    """The single multiset comparison every generation path shares. A permutation of the canonical
    chain order is CORRECT (RULER asks for a set of names); an omission or a duplicate is not; and
    non-set tasks keep byte-identical exact-string equality. The end-to-end blocks drive the real
    evaluate_generation with a scripted decoder, so the wiring (dataset.cfg.task -> scoring) is
    covered too, on a ruler_vt dataset and on a copy dataset."""
    from needle_task.train import SET_ANSWER_TASKS, answer_matches, evaluate_generation, load_torch
    load_torch()                                              # train.py lazy-loads torch for its callers
    assert SET_ANSWER_TASKS == frozenset({"ruler_vt"})
    tgt = "abc def ghi jkl mno"
    assert answer_matches("ruler_vt", tgt, tgt)
    assert answer_matches("ruler_vt", "mno jkl ghi def abc", tgt), "permuted names are correct"
    assert not answer_matches("ruler_vt", "abc def ghi jkl", tgt), "an omitted name fails"
    assert not answer_matches("ruler_vt", "abc abc ghi jkl mno", tgt), "a duplicated name fails"
    assert not answer_matches("ruler_vt", tgt + " abc", tgt), "an extra copy fails"
    for task in ("copy", "assoc_recall", "s_niah", "khop", "lm_vt", "alias_chain"):
        assert answer_matches(task, tgt, tgt)
        assert not answer_matches(task, "mno jkl ghi def abc", tgt), f"{task} must stay order-sensitive"

    dev = torch.device("cpu")
    cfg = vt_cfg(_corpus("tinystories"))
    tok = CharTokenizer(cfg)
    ds = NeedleDataset(cfg, "val", tok)
    names = ds[0]["answer"].split()
    perm = " ".join(reversed(names))
    dup = " ".join(names[:-1] + names[:1])                    # same length: one name duplicated, one lost
    assert perm != ds[0]["answer"] and len(dup) == len(ds[0]["answer"])
    assert evaluate_generation(_Scripted(perm, tok), ds, tok, dev, 1, False) == 1.0
    assert evaluate_generation(_Scripted(dup, tok), ds, tok, dev, 1, False) == 0.0

    ccfg = DataConfig(task="copy", haystack="filler", context_length=64, num_needles=2,
                      needle_length=4, train_examples=32, seed=1)
    ctok = CharTokenizer(ccfg)
    cds = NeedleDataset(ccfg, "val", ctok)
    ans = cds[0]["answer"]
    assert ans[::-1] != ans, "fixture must not be palindromic"
    st = {}
    assert evaluate_generation(_Scripted(ans, ctok), cds, ctok, dev, 1, False, stats=st) == 1.0
    assert st["pos_hit"] == st["pos_n"] > 0, "positional accuracy must be 1.0 on the exact decoder"
    assert st["live_n"] == sum(c != "~" for c in ans) and st["live_hit"] == st["live_n"], \
        "live counts must EXCLUDE dead-walk (~) targets (the khop paper's metric, 2402.09268 App C.1)"
    kcfg2 = k_cfg(khop_k=2, context_length=24, train_examples=8)
    ktok2 = CharTokenizer(kcfg2)
    kds2 = NeedleDataset(kcfg2, "val", ktok2)
    kans = kds2[0]["answer"]
    assert "~" in kans, "khop fixture must contain dead walks"
    kst = {}
    assert evaluate_generation(_Scripted(kans, ktok2), kds2, ktok2, dev, 1, False, stats=kst) == 1.0
    assert kst["live_n"] == sum(c != "~" for c in kans) < kst["pos_n"] == len(kans), \
        "on khop the live denominator must be strictly smaller (tildes excluded)"
    assert evaluate_generation(_Scripted(ans[::-1], ctok), cds, ctok, dev, 1, False) == 0.0
    print("set-answer scoring: ruler_vt is order-insensitive, every other task is unchanged")


def test_ruler_vt_cli_smoke():
    """The real trainer, end to end on ruler_vt over a tiny corpus: --curriculum-evict (on by
    default) must fall back for this lm-family task instead of raising, and the final generation
    pass must run (it is skipped only for lm_text)."""
    with tempfile.TemporaryDirectory() as d:
        corpus = Path(d) / "tiny.txt"
        corpus.write_text(Path(_corpus("tinystories")).read_text())
        cmd = [sys.executable, "-m", "needle_task.train", "--task", "ruler_vt",
               "--text-path", str(corpus), "--device", "cpu",
               "--n-layers", "1", "--d-model", "32", "--n-heads", "2", "--d-ff", "64",
               "--context-length", "512", "--max-seq-len", "512", "--chain-length", "4",
               "--key-length", "3", "--value-length", "2", "--train-examples", "32",
               "--epochs", "1", "--batch-size", "4", "--generation-examples", "4", "--no-progress"]
        r = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent),
                           capture_output=True, text=True)
    assert r.returncode == 0, f"trainer exited {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    assert "task=ruler_vt" in r.stdout, f"run summary missing the task:\n{r.stdout[-2000:]}"
    assert "final_generation_exact=" in r.stdout, f"no final generation:\n{r.stdout[-2000:]}"
    print("ruler_vt cli smoke ok:",
          [l for l in r.stdout.splitlines() if l.startswith("final_generation_exact")][0])


def test_khop_wide_alphabet():
    """khop at |Sigma| > 10 (the khopwide suite): the tokenizer bound is the NOISE alphabet for
    this task, generation stays consecutive-differ over exactly |Sigma| letters, and answers
    still match the reference walk. Pins the 2026-08-11 guard fix (the [1,10] digit-payload
    bound wrongly rejected wide-alphabet khop)."""
    import random

    from needle_task.config import DataConfig
    from needle_task.data import CharTokenizer, _khop_walk, generate_example

    S = 16
    cfg = DataConfig(task="khop", context_length=64, payload_vocab_size=S, khop_k=4,
                     haystack="filler", max_seq_len=10**6, seed=0, train_examples=8)
    CharTokenizer(cfg)                                        # must not raise at S > 10
    seen = set()
    for i in range(20):
        ex = generate_example(cfg, random.Random(i))
        seq = ex.sequence
        body = seq[1:].split("?")[0]
        k, s = int(body[0]), body[1:]
        seen |= set(s)
        assert all(a != b for a, b in zip(s, s[1:])), "consecutive characters must differ"
        idx, ok = _khop_walk(s, k)
        expected = "".join(s[j] if o else "~" for j, o in zip(idx, ok))
        got = seq.split("=", 1)[1].rstrip("$")
        assert got == expected[: len(got)], "answer must be the walk's per-position image"
        assert ex.answer == got, "answer field and sequence answer must agree"
    assert 10 < len(seen) <= S, f"alphabet must exceed the digit bound and stay within Sigma ({len(seen)})"
    try:
        CharTokenizer(DataConfig(task="assoc_recall", payload_vocab_size=16, max_seq_len=10**6,
                                 seed=0, train_examples=8))
        raise AssertionError("digit-payload tasks must keep the [1, 10] bound")
    except ValueError:
        pass
    print(f"khop wide alphabet ok (|Sigma|={S}, {len(seen)} letters seen, walks verified, "
          "digit bound preserved)")


def test_token_acc_live_metric():
    """evaluate()'s token_acc_live (the --stage-gate-metric token_acc_live gate, 2026-08-16):
    with null_id it must score exactly the non-'~' answer positions, and with null_id=None it
    must equal token_acc bit-for-bit. Deterministic membership so the hand recount sees the
    same forward."""
    from functools import partial

    from torch.utils.data import DataLoader

    from experiments.parallel_train import evaluate
    from needle_task.data import collate_examples
    from needle_task.ssa import build_ssa_model
    from needle_task.ssa_parallel import forward_parallel, n_chunks, replay

    torch.manual_seed(3)
    cfg = k_cfg(khop_k=8, train_examples=64)                   # deep hops -> plenty of '~'
    tok = CharTokenizer(cfg)
    ds = NeedleDataset(cfg, "val", tok)
    loader = DataLoader(ds, batch_size=4, collate_fn=partial(collate_examples, pad_id=tok.pad_id))
    model = build_ssa_model(vocab_size=tok.vocab_size, pad_id=tok.pad_id, max_seq_len=512,
                            n_layers=1, d_model=32, n_heads=2, d_ff=64, dropout=0.0,
                            chunk_size=8, mem_chunks=6, window_chunks=1)
    decide = lambda e, k, full_ids: ((full_ids * 7 + 3) % 13 + full_ids.cumsum(1)).argmin(1)
    mask_fn = lambda ids: replay(ids.size(0), n_chunks(ids.size(1), model.cfg.chunk_size),
                                 model.cfg, ids.device, decide)
    null = tok.stoi["~"]
    out = evaluate(model, loader, torch.device("cpu"), mask_fn, null_id=null)
    base = evaluate(model, loader, torch.device("cpu"), mask_fn, null_id=None)
    assert base["token_acc_live"] == base["token_acc"], "null_id=None must leave live == token_acc"
    hits = live_hits = n = live_n = 0
    with torch.no_grad():
        for batch in loader:
            ids, am = batch["input_ids"], batch["answer_mask"]
            logits = forward_parallel(model, ids, mask_fn(ids))
            preds, tgt, m = logits[:, :-1].argmax(-1), ids[:, 1:], am[:, 1:]
            hits += ((preds == tgt) & m).sum().item(); n += m.sum().item()
            lm = m & (tgt != null)
            live_hits += ((preds == tgt) & lm).sum().item(); live_n += lm.sum().item()
    assert 0 < live_n < n, "fixture must contain '~' answer targets (else the test is vacuous)"
    assert abs(out["token_acc"] - hits / n) < 1e-12
    assert abs(out["token_acc_live"] - live_hits / live_n) < 1e-12
    print(f"token_acc_live ok ({n - live_n}/{n} null targets excluded; recount matches)")


if __name__ == "__main__":
    test_khop_matches_reference()
    test_khop_curriculum()
    test_ruler_vt_generator()
    test_ruler_vt_curriculum()
    test_set_answer_scoring()
    test_ruler_vt_cli_smoke()
    test_khop_wide_alphabet()
    test_token_acc_live_metric()
    print("khop reference + curriculum + wide alphabet, ruler_vt both corpora, set-answer, "
          "cli, token_acc_live ok")
