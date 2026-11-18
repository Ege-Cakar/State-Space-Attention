"""Source spans index actual sequence tokens across task prefixes and chunk boundaries."""
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from needle_task import train
from needle_task.config import DataConfig
from needle_task.data import CharTokenizer, Example, NeedleDataset, generate_example
from needle_task.ssa_parallel import Membership
import grpo_train
import parallel_train
from token_train import needle_chunk_retention


def test_generated_source_spans():
    cases = [(task, {}) for task in ("copy", "cued_copy", "assoc_recall", "s_niah", "mqar", "lm_text")]
    cases += [(task, {"alias_query": mode}) for task in ("alias_chain", "lm_vt") for mode in ("name", "value")]
    cases += [("ruler_vt", {"vt_chains": 2})]
    cases += [("khop", {"khop_k": k}) for k in (0, 2, 12)]
    cases += [("ngram_lookup", {"ngram_mode": mode}) for mode in ("prefix", "suffix")]
    with patch("needle_task.data._lm_vt_docs", return_value=["A little story about a fox. " * 200]), \
         patch("needle_task.data._lm_corpus", return_value=["A little story about a fox. " * 200]):
        for task, extra in cases:
            cfg = DataConfig(task=task, context_length=512, train_examples=16, num_pairs=4,
                             num_triggered=2, chain_length=1, **extra)
            ds = NeedleDataset(cfg, "train", CharTokenizer(cfg))
            for i in range(len(ds)):
                ex, item = generate_example(cfg, random.Random(ds.seed + i)), ds[i]
                assert item["sequence"] == ex.sequence
                assert [ex.sequence[s:s + n] for s, n in item["needle_spans"]] == list(ex.needles), (task, extra)
                if item["answer_spans"]:
                    sources = "".join(ex.sequence[s:s + n] for s, n in item["answer_spans"])
                    assert len(sources) == len(ex.answer)
                    assert all(a == b or (task == "khop" and b == "~") for a, b in zip(sources, ex.answer))


def test_retention_at_chunk_boundaries():
    train.load_torch()
    C, T = 8, 8
    # Prefix-free variable tracking: the first digit is at position 15, the second at 16.
    # Copy supplies a one-character BOS and exercises the same two physical positions.
    for task in ("lm_vt", "copy"):
        cfg = DataConfig(task=task, train_examples=1, key_length=3, value_length=2, alias_query="name")
        tok = CharTokenizer(cfg)
        context = "x" * 5 + "VAR abc = 41 . " + "x" * 28 if task == "lm_vt" else "x" * 14 + "41" + "x" * 32
        prefix = context + "?abc=" if task == "lm_vt" else "^" + context + "?="
        ex = Example(context, "41", prefix + "41$", len(prefix), len(prefix) + 2,
                     ("VAR abc = 41 . ",) if task == "lm_vt" else ("41",),
                     (5,) if task == "lm_vt" else (14,), source_offset=0 if task == "lm_vt" else 1)
        with patch("needle_task.data.generate_example", return_value=ex):
            item = NeedleDataset(cfg, "train", tok)[0]
        assert item["answer_spans"] == ((15, 2),)
        ids = item["input_ids"]
        logits = torch.zeros(1, len(ids), tok.vocab_size)
        logits[0, :-1].scatter_(1, ids[1:, None], 1.0)
        logits[0, ex.answer_start].zero_()  # first answer digit correct; second incorrect

        for resident in (1, 2):
            mem = Membership(torch.full((1, T, 1), resident), torch.ones(T, 1, dtype=torch.bool),
                             torch.empty(1, 0, 2, dtype=torch.long), torch.empty(1, 0, 1, dtype=torch.long),
                             torch.empty(1, 0, dtype=torch.long))
            trace = (mem.residents * C).permute(1, 0, 2)

            class Model(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.cfg = SimpleNamespace(chunk_size=C, window_chunks=1, pad_id=tok.pad_id)

                def forward(self, x, sample_evict=False, **kw):
                    out, tr = logits.expand(len(x), -1, -1), trace.expand(-1, len(x), -1)
                    return (out, None, tr) if sample_evict else (out, tr)

            model = Model()
            mask_fn = lambda x: mem
            funcs = (train.evaluate_needle_locality, grpo_train.evaluate_needle_locality)
            results = [fn(model, [item], "cpu", 1) for fn in funcs]
            with patch.object(parallel_train, "forward_parallel", return_value=logits):
                results.append(parallel_train.needle_locality(model, [item], "cpu", 1, mask_fn))
            source_positions = [p for s, n in item["needle_spans"] for p in range(s, s + n)]
            retained = sum(p // C == resident for p in source_positions) / len(source_positions)
            lost = sum(p // C != resident for p in source_positions) / len(source_positions)
            expected = dict(needle_memory=retained, needle_window=0.0, needle_lost=lost,
                                      acc_memory=float(resident == 1), acc_window=0.0, acc_lost=float(resident == 2))
            for result in results:                        # the parallel block also logs hop-level keys
                assert {k: result[k] for k in expected} == expected
            sampled = grpo_train.sampled_needle_locality(model, [item], "cpu", 1, 2)
            assert sampled["samp_memory"] == retained
            chunks = {p // C for p in source_positions}
            assert needle_chunk_retention([item], mem, C, 1) == dict(
                chunk_recall=1 / len(chunks), all_available=0.0, required_chunks=len(chunks))


def test_oracle_chunk_boundaries():
    spans = [[(7, 1)], [(8, 1)], [(7, 2)], []]
    expected = torch.tensor([[0, -1], [8, -1], [0, 8], [-1, -1]])
    for module in (grpo_train,):
        assert torch.equal(module.oracle_keep_from_spans(spans, 8, "cpu"), expected)


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_generated_source_spans()
    test_retention_at_chunk_boundaries()
    test_oracle_chunk_boundaries()
    print("source coordinates: generated spans, retention buckets and oracle boundaries pass")
