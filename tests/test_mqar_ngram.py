"""Legacy character MQAR adaptation and ngram_lookup
(Jelassi et al.'s query-position pair): generator invariants and the multi-span answer mask."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from needle_task.config import DataConfig  # noqa: E402
from needle_task.data import CharTokenizer, NeedleDataset, generate_example  # noqa: E402


def _mqar_cfg(**kw):
    base = dict(task="mqar", context_length=256, payload_vocab_size=26, key_length=2,
                value_length=2, mqar_pairs=12, mqar_queries=6, train_examples=8,
                max_seq_len=512)
    base.update(kw)
    return DataConfig(**base)


def test_mqar_layout_and_spans():
    cfg = _mqar_cfg()
    ex = generate_example(cfg, random.Random(0))
    assert ex.sequence == "^" + ex.context + "$" and len(ex.context) == 256
    pw = cfg.key_length + cfg.value_length
    pairs = {ex.context[i * pw: i * pw + 2]: ex.context[i * pw + 2: i * pw + 4]
             for i in range(12)}
    assert len(pairs) == 12, "keys must be unique"
    assert "x" not in "".join(pairs.keys()), "filler char excluded from the key alphabet"
    assert len(ex.mask_spans) == 6
    for a, b in ex.mask_spans:                                # every supervised span is the value
        key = ex.sequence[a - 2: a]                           # of the key restated just before it
        assert ex.sequence[a:b] == pairs[key]
    # determinism
    ex2 = generate_example(cfg, random.Random(0))
    assert ex2.sequence == ex.sequence and ex2.mask_spans == ex.mask_spans


def test_mqar_dataset_mask_is_multispan():
    cfg = _mqar_cfg()
    tok = CharTokenizer(cfg)
    item = NeedleDataset(cfg, "train", tok)[0]
    am = item["answer_mask"]
    assert int(am.sum()) == 6 * cfg.value_length              # exactly the queried value chars
    assert not bool(am[: 12 * 4].any()), "the pair block is never supervised"


def test_mqar_alpha_skews_pair_choice():
    early = generate_example(_mqar_cfg(mqar_alpha=8.0, mqar_queries=32, context_length=512,
                                       mqar_pairs=8), random.Random(1))
    late = generate_example(_mqar_cfg(mqar_alpha=0.125, mqar_queries=32, context_length=512,
                                      mqar_pairs=8), random.Random(1))
    mean_idx = lambda ex: sum(p // 4 for p in ex.positions) / len(ex.positions)
    assert mean_idx(early) < mean_idx(late)


def test_ngram_modes():
    for mode in ("suffix", "prefix"):
        cfg = DataConfig(task="ngram_lookup", context_length=200, payload_vocab_size=26,
                         ngram_n=5, ngram_k=8, ngram_mode=mode, train_examples=8,
                         max_seq_len=512)
        starts = set()
        for seed in range(6):
            ex = generate_example(cfg, random.Random(seed))
            p = ex.positions[0]
            cue, answer = ex.context[p: p + 5], ex.context[p + 5: p + 13]
            assert ex.query == cue and ex.answer == answer
            assert ex.context.count(cue) == 1, "cue must be unique in the content"
            expect = ("^" + cue + "?" + ex.context + "=" if mode == "prefix"
                      else "^" + ex.context + "?" + cue + "=")
            assert ex.sequence == expect + answer + "$"
            starts.add(ex.answer_start)
        assert len(starts) == 1, "fixed dims must give a constant answer_start (whole-batch gen)"


if __name__ == "__main__":
    test_mqar_layout_and_spans()
    test_mqar_dataset_mask_is_multispan()
    test_mqar_alpha_skews_pair_choice()
    test_ngram_modes()
    print("test_mqar_ngram ok")
