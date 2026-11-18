"""Data preparation and evaluation contracts for the subword SLM pipeline."""
import json
import math
import sys
from pathlib import Path
import types

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class TinyTokenizer:
    vocab_size = 64

    def __init__(self):
        self.calls = []

    def _tokens(self, text):
        if text == "abc":
            return [63], [(0, 3)]
        if text == "ab":
            return [10], [(0, 2)]
        return [ord(c) % 50 + 1 for c in text], [(i, i + 1) for i in range(len(text))]

    def encode(self, text, *, add_special_tokens):
        self.calls.append((text, add_special_tokens, False))
        ids, _ = self._tokens(text)
        return ([60] if add_special_tokens else []) + ids

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        self.calls.append((text, add_special_tokens, return_offsets_mapping))
        ids, offsets = self._tokens(text)
        if add_special_tokens:
            ids, offsets = [60] + ids, [(0, 0)] + offsets
        return {"input_ids": ids, "offset_mapping": offsets}


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def records(root):
    return [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]


def test_qa_canonical_target_retains_all_scoring_aliases(tmp_path):
    from needle_task.slm.prepare import prepare_ruler_jsonl
    source=jsonl(tmp_path/'qa.jsonl',[{'id':1,'input':'question','outputs':['Paris','City of Paris']}])
    prepare_ruler_jsonl(source,tmp_path/'out',task='qa_1',tokenizer_name='tiny',tokenizer_revision='v1',
        split='train',prompt_add_special_tokens=False,completion_add_special_tokens=False,
        completion_format='first',answer_prefix_policy='append',tokenizer=TinyTokenizer())
    row=records(tmp_path/'out')[0]
    assert row['completion']=='Paris' and row['outputs']==['Paris','City of Paris']


def test_lm_jsonl_records_source_tokenizer_and_policy(tmp_path):
    from needle_task.slm.prepare import prepare_lm_jsonl
    from needle_task.slm.data import TokenCorpus, file_hash

    source = jsonl(tmp_path / "lm.jsonl", [{"body": "ab"}, {"body": "c"}])
    tokenizer = TinyTokenizer()
    manifest = prepare_lm_jsonl(source, tmp_path / "prepared", tokenizer_name="tiny",
        tokenizer_revision="rev-1", text_field="body", split="train",
        add_special_tokens=False, tokenizer=tokenizer)

    corpus = TokenCorpus(tmp_path / "prepared", verify=True)
    assert corpus.tokens.tolist() == [10, ord("c") % 50 + 1]
    assert manifest["provenance"] == {
        "format": "lm-text-jsonl", "split": "train",
        "source": {"path": str(source.resolve()), "bytes": source.stat().st_size,
                   "sha256": file_hash(source), "rows": 2},
        "tokenizer": {"name": "tiny", "revision": "rev-1", "vocab_size": 64},
        "policy": {"text_field": "body", "add_special_tokens": False},
    }


def test_text_supervision_tokenizes_prompt_independently_and_maps_explicit_spans(tmp_path):
    from needle_task.slm.prepare import prepare_supervised_jsonl
    from needle_task.slm.data import ExampleCorpus

    source = jsonl(tmp_path / "task.jsonl", [{
        "id": "one", "prompt": "ab", "completion": "c",
        "source_spans": [{"name": "needle", "start": 0, "end": 2, "unit": "char"}],
    }])
    tokenizer = TinyTokenizer()
    prepare_supervised_jsonl(source, tmp_path / "prepared", format="text",
        tokenizer_name="tiny", tokenizer_revision="rev-1", split="train",
        prompt_add_special_tokens=False, completion_add_special_tokens=False,
        tokenizer=tokenizer)

    corpus = ExampleCorpus(tmp_path / "prepared", verify=True)
    assert corpus.tokens.tolist() == [10, ord("c") % 50 + 1]
    assert corpus.labels.tolist() == [-100, ord("c") % 50 + 1]
    assert not any(call[0] == "abc" for call in tokenizer.calls)
    row = records(tmp_path / "prepared")[0]
    assert row["prompt_length"] == 1
    assert row["source_spans"] == [{"name": "needle", "start": 0, "end": 1,
                                     "unit": "token", "char_start": 0, "char_end": 2}]


def test_span_units_and_boundaries_are_never_guessed(tmp_path):
    from needle_task.slm.prepare import prepare_supervised_jsonl

    source = jsonl(tmp_path / "bad.jsonl", [{
        "prompt": "ab", "completion": "c", "source_spans": [{"start": 0, "end": 1}],
    }])
    with pytest.raises(ValueError, match="unit.*char"):
        prepare_supervised_jsonl(source, tmp_path / "prepared", format="text",
            tokenizer_name="tiny", tokenizer_revision="rev-1", split="train",
            prompt_add_special_tokens=False, completion_add_special_tokens=False,
            tokenizer=TinyTokenizer())


def test_tokenized_supervision_preserves_integer_symbols_and_query_indices(tmp_path):
    from needle_task.slm.prepare import prepare_supervised_jsonl
    from needle_task.slm.data import ExampleCorpus

    source = jsonl(tmp_path / "mqar.jsonl", [{
        "id": "m1", "task": "mqar", "input_ids": [5, 1, 8, 2],
        "labels": [-100, -100, 8, 2], "query_indices": [2, 3],
        "source_spans": [{"start": 0, "end": 2, "unit": "token"}],
    }])
    prepare_supervised_jsonl(source, tmp_path / "prepared", format="tokens",
        tokenizer_name="symbol-vocab", tokenizer_revision="v1", split="train", vocab_size=16)
    corpus = ExampleCorpus(tmp_path / "prepared", verify=True)
    assert corpus.tokens.tolist() == [5, 1, 8, 2]
    assert corpus.labels.tolist() == [-100, -100, 8, 2]
    assert records(tmp_path / "prepared")[0]["query_indices"] == [2, 3]


def test_ruler_import_preserves_official_fields_and_requires_multi_output_format(tmp_path):
    from needle_task.slm.prepare import RULER_METRICS, RULER_TASKS, prepare_ruler_jsonl

    assert RULER_TASKS == (
        "niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
        "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery",
        "vt", "cwe", "fwe", "qa_1", "qa_2")
    assert RULER_METRICS == {
        **{task: "ruler_string_match_all" for task in RULER_TASKS[:-2]},
        "qa_1": "ruler_string_match_part", "qa_2": "ruler_string_match_part"}
    source = jsonl(tmp_path / "ruler.jsonl", [{
        "input": "Q", "outputs": ["a", "b"], "task": "niah_multiquery", "id": "7",
    }])
    with pytest.raises(ValueError, match="completion_format"):
        prepare_ruler_jsonl(source, tmp_path / "bad", task="niah_multiquery",
            tokenizer_name="tiny", tokenizer_revision="r", split="train",
            prompt_add_special_tokens=False, completion_add_special_tokens=False,
            tokenizer=TinyTokenizer())
    manifest = prepare_ruler_jsonl(source, tmp_path / "ok", task="niah_multiquery",
        completion_format="json", tokenizer_name="tiny", tokenizer_revision="r", split="train",
        prompt_add_special_tokens=False, completion_add_special_tokens=False,
        tokenizer=TinyTokenizer())
    row = records(tmp_path / "ok")[0]
    assert {key: row[key] for key in ("input", "outputs", "task", "id")} == {
        "input": "Q", "outputs": ["a", "b"], "task": "niah_multiquery", "id": "7"}
    assert row["completion"] == '["a", "b"]'
    assert manifest["provenance"]["ruler_metric"] == "ruler_string_match_all"

    with pytest.raises(ValueError, match="completion_delimiter"):
        prepare_ruler_jsonl(source, tmp_path / "delimiter", task="niah_multiquery",
            completion_format="delimiter", tokenizer_name="tiny", tokenizer_revision="r",
            split="train", prompt_add_special_tokens=False,
            completion_add_special_tokens=False, tokenizer=TinyTokenizer())
    assert not (tmp_path / "delimiter").exists()


def test_ruler_answer_prefix_requires_policy_and_appends_at_most_once(tmp_path):
    from needle_task.slm.prepare import prepare_ruler_jsonl

    source = jsonl(tmp_path / "ruler-prefix.jsonl", [
        {"input": "Q", "outputs": ["a"], "answer_prefix": " Answer:", "index": 3},
        {"input": "Q Answer:", "outputs": ["b"], "answer_prefix": " Answer:", "index": 4},
    ])
    common = dict(task="niah_single_1", tokenizer_name="tiny", tokenizer_revision="r",
                  split="train", prompt_add_special_tokens=False,
                  completion_add_special_tokens=False, tokenizer=TinyTokenizer())
    with pytest.raises(ValueError, match="answer_prefix_policy"):
        prepare_ruler_jsonl(source, tmp_path / "missing", **common)
    manifest = prepare_ruler_jsonl(source, tmp_path / "append",
        answer_prefix_policy="append", **common)
    rows = records(tmp_path / "append")
    assert rows[0]["input"] == "Q" and rows[0]["answer_prefix"] == " Answer:"
    assert [row["training_prompt"] for row in rows] == ["Q Answer:", "Q Answer:"]
    assert all(row["training_prompt"].count("Answer:") == 1 for row in rows)
    assert manifest["provenance"]["policy"]["answer_prefix"] == "append"

    ignored = prepare_ruler_jsonl(source, tmp_path / "ignore",
        answer_prefix_policy="ignore", **common)
    assert [row["training_prompt"] for row in records(tmp_path / "ignore")] == ["Q", "Q Answer:"]
    assert ignored["provenance"]["policy"]["answer_prefix"] == "ignore"


def test_metrics_remain_semantically_distinct_and_validate_mqar_indices():
    from needle_task.slm.evaluate import score_predictions

    preds, refs = ["foo and BAR", "x"], [["foo", "bar"], ["z", "x"]]
    assert score_predictions("ruler_string_match_all", preds, refs) == 75.0
    assert score_predictions("ruler_string_match_part", preds, refs) == 100.0
    assert score_predictions("mkvt_answer_exact", [[1, 2], [3]], [[1, 2], [4]]) == 0.5
    assert score_predictions("khop_whole_sequence_exact", [[1, 2]], [[1, 2]]) == 1.0
    assert score_predictions("mqar_query_accuracy", [[0, 2, 3]], [[0, 2, 4]],
                             query_indices=[[1, 2]]) == 0.5
    with pytest.raises(ValueError, match="query index"):
        score_predictions("mqar_query_accuracy", [[0]], [[0]], query_indices=[[1]])
    with pytest.raises(ValueError, match="query index"):
        score_predictions("mqar_query_accuracy", [[0]], [[0]], query_indices=[[0]])


class ZeroModel(torch.nn.Module):
    def __init__(self, vocab=4, dtype=torch.float32):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.25))
        self.vocab = vocab
        self.dtype = dtype
        self.calls = []

    def forward(self, input_ids, *, attention_mask, phase, grad_checkpoint):
        self.calls.append((attention_mask.clone(), phase, grad_checkpoint))
        return (torch.zeros(*input_ids.shape, self.vocab, device=input_ids.device) +
                self.bias * 0).to(self.dtype)


def test_heldout_nll_counts_shifted_targets_and_preserves_model_state(tmp_path):
    from needle_task.slm.data import TokenCorpus, write_corpus
    from needle_task.slm.evaluate import heldout_nll

    write_corpus(tmp_path, [[0, 1, 2, 3]], vocab_size=4, provenance={})
    model = ZeroModel(); model.train()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    result = heldout_nll(model, TokenCorpus(tmp_path), batch_rows=1, context=4, device="cpu")
    assert result["targets"] == 3
    assert result["nll"] == pytest.approx(3 * math.log(4))
    assert result["perplexity"] == pytest.approx(4)
    assert model.training and all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(phase is None and checkpoint is False and mask.dtype == torch.bool
               for mask, phase, checkpoint in model.calls)


def test_heldout_nll_accumulates_bfloat16_logits_in_float32(tmp_path):
    from needle_task.slm.data import TokenCorpus, write_corpus
    from needle_task.slm.evaluate import heldout_nll

    write_corpus(tmp_path, [[0, 1, 2, 3]], vocab_size=4, provenance={})
    result = heldout_nll(ZeroModel(dtype=torch.bfloat16), TokenCorpus(tmp_path),
                         batch_rows=1, context=4, device="cpu")
    assert result["nll"] == pytest.approx(3 * math.log(4), rel=1e-6)


class NextTokenModel(torch.nn.Module):
    def __init__(self, vocab=8):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.vocab = vocab
        self.calls = []

    def forward(self, input_ids, *, attention_mask, phase, grad_checkpoint):
        self.calls.append((input_ids.shape[1], phase, grad_checkpoint, attention_mask.dtype))
        logits = torch.full((*input_ids.shape, self.vocab), -20.0)
        next_ids = (input_ids + 1) % self.vocab
        logits.scatter_(-1, next_ids.unsqueeze(-1), 20.0)
        return logits + self.weight * 0


def test_greedy_generation_is_hard_full_prefix_and_refuses_truncation():
    from needle_task.slm.evaluate import greedy_generate

    model = NextTokenModel(); model.train()
    before = model.weight.detach().clone()
    result = greedy_generate(model, torch.tensor([[1, 2]]), max_new_tokens=2,
                             context_limit=4, device="cpu")
    assert result["sequences"].tolist() == [[1, 2, 3, 4]]
    assert result["strategy"] == "full_prefix_recompute"
    assert result["demonstrates_bounded_inference_allocation"] is False
    assert model.training and torch.equal(before, model.weight)
    assert model.calls == [(2, None, False, torch.bool), (3, None, False, torch.bool)]
    with pytest.raises(ValueError, match="context"):
        greedy_generate(model, torch.tensor([[1, 2, 3]]), max_new_tokens=2,
                        context_limit=4, device="cpu")


def test_checkpoint_loading_uses_model_subconfig_and_strict_state(tmp_path, monkeypatch):
    from needle_task.slm.evaluate import load_checkpoint_model

    expected = NextTokenModel()
    checkpoint = {"config": {"model": {"family": "fixture"}}, "model": expected.state_dict(),
                  "step": 3, "tokens": 12, "identity": "run-id",
                  "provenance": {"source": {"commit": "abc"}}}
    path = tmp_path / "checkpoint.pt"; torch.save(checkpoint, path)
    seen = []
    module = types.ModuleType("needle_task.slm.models")
    module.make_model = lambda config: seen.append(config) or NextTokenModel()
    monkeypatch.setitem(sys.modules, "needle_task.slm.models", module)

    model, loaded = load_checkpoint_model(path, device="cpu")
    assert seen == [{"family": "fixture"}]
    assert model.evaluation_precision == "float32"
    assert loaded["step"] == 3 and torch.equal(model.weight, expected.weight)


def test_bfloat16_checkpoint_evaluation_rejects_cpu(tmp_path, monkeypatch):
    from needle_task.slm.evaluate import load_checkpoint_model

    expected = NextTokenModel()
    checkpoint = {"config": {"model": {"family": "fixture"}, "precision": "bfloat16"},
                  "model": expected.state_dict(), "step": 3, "tokens": 12,
                  "identity": "run-id", "provenance": {"source": {"commit": "abc"}}}
    path = tmp_path / "checkpoint.pt"; torch.save(checkpoint, path)
    module = types.ModuleType("needle_task.slm.models")
    module.make_model = lambda _: NextTokenModel()
    monkeypatch.setitem(sys.modules, "needle_task.slm.models", module)
    with pytest.raises(ValueError, match="bfloat16.*CUDA"):
        load_checkpoint_model(path, device="cpu")


def test_checkpoint_context_override_changes_only_nonparameter_cap(tmp_path, monkeypatch):
    from needle_task.slm.data import file_hash
    from needle_task.slm.evaluate import checkpoint_report, load_checkpoint_model
    from needle_task.transformer import TransformerConfig

    class ContextModel(NextTokenModel):
        def __init__(self):
            super().__init__()
            self.reader = types.SimpleNamespace(cfg=TransformerConfig(
                vocab_size=8, max_seq_len=4, n_layers=1, d_model=8, n_heads=1, d_ff=8,
                dropout=0.0))

    expected = ContextModel()
    config = {"architecture": "transformer", "reader": {"max_seq_len": 4}}
    checkpoint = {"config": {"model": config}, "model": expected.state_dict(),
                  "step": 3, "tokens": 12, "identity": "run-id",
                  "provenance": {"source": {"commit": "abc"}}}
    path = tmp_path / "checkpoint.pt"; torch.save(checkpoint, path)
    module = types.ModuleType("needle_task.slm.models")
    module.make_model = lambda _: ContextModel()
    monkeypatch.setitem(sys.modules, "needle_task.slm.models", module)

    model, loaded = load_checkpoint_model(path, device="cpu", context_limit=8)
    assert model.reader.cfg.max_seq_len == 8
    assert loaded["config"]["model"]["reader"]["max_seq_len"] == 4
    assert model.evaluation_context_override == {
        "field": "max_seq_len", "checkpoint": 4, "evaluation": 8}
    assert torch.equal(model.weight, expected.weight)
    assert checkpoint_report(path, loaded, model) == {
        "path": str(path.resolve()), "sha256": file_hash(path), "identity": "run-id",
        "step": 3, "tokens": 12, "source": {"commit": "abc"},
        "provenance": {"source": {"commit": "abc"}}, "precision": "float32",
        "context_override": {"field": "max_seq_len", "checkpoint": 4, "evaluation": 8},
    }


def test_exact_generation_uses_reference_lengths_and_supervised_label_suffixes(tmp_path):
    from needle_task.slm.prepare import prepare_supervised_jsonl
    from needle_task.slm.evaluate import evaluate_prepared

    source = jsonl(tmp_path / "khop.jsonl", [
        {"id": "k1", "task": "khop", "input_ids": [1, 2, 3, 4],
         "labels": [-100, -100, 3, 4]},
        {"id": "k2", "task": "khop", "input_ids": [4, 5, 6],
         "labels": [-100, -100, 6]},
    ])
    prepare_supervised_jsonl(source, tmp_path / "prepared", format="tokens",
        tokenizer_name="symbols", tokenizer_revision="v1", split="test", vocab_size=8)
    result = evaluate_prepared(NextTokenModel(), tmp_path / "prepared",
        metric="khop_whole_sequence_exact", generation_length="reference_length",
        max_new_tokens=9, context_limit=4, device="cpu")
    assert result["score"] == 1.0 and result["examples"] == 2
    assert result["score_scale"] == "fraction"
    assert result["generation_length"] == "reference_length"
    assert result["generation_strategy"] == "full_prefix_recompute"
    with pytest.raises(ValueError, match='max_new_tokens'):
        evaluate_prepared(NextTokenModel(), tmp_path / 'prepared',
            metric='khop_whole_sequence_exact', generation_length='reference_length',
            max_new_tokens=1, context_limit=4, device='cpu')


def test_exact_generation_rejects_fixed_length_and_noncontiguous_targets(tmp_path):
    from needle_task.slm.prepare import prepare_supervised_jsonl
    from needle_task.slm.evaluate import evaluate_prepared

    source = jsonl(tmp_path / "bad.jsonl", [{"input_ids": [1, 2, 3, 4],
        "labels": [-100, 2, -100, 4]}])
    prepare_supervised_jsonl(source, tmp_path / "prepared", format="tokens",
        tokenizer_name="symbols", tokenizer_revision="v1", split="test", vocab_size=8)
    with pytest.raises(ValueError, match="reference_length"):
        evaluate_prepared(NextTokenModel(), tmp_path / "prepared",
            metric="khop_whole_sequence_exact", generation_length="fixed",
            max_new_tokens=2, context_limit=4, device="cpu")
    with pytest.raises(ValueError, match="contiguous.*suffix"):
        evaluate_prepared(NextTokenModel(), tmp_path / "prepared",
            metric="khop_whole_sequence_exact", generation_length="reference_length",
            max_new_tokens=2, context_limit=4, device="cpu")


def test_exact_generation_scores_supervised_labels_not_input_suffix(tmp_path):
    from needle_task.slm.prepare import prepare_supervised_jsonl
    from needle_task.slm.evaluate import evaluate_prepared

    source = jsonl(tmp_path / "labels.jsonl", [{"input_ids": [1, 2, 3, 4],
        "labels": [-100, -100, 3, 5]}])
    prepare_supervised_jsonl(source, tmp_path / "prepared", format="tokens",
        tokenizer_name="symbols", tokenizer_revision="v1", split="test", vocab_size=8)
    result = evaluate_prepared(NextTokenModel(), tmp_path / "prepared",
        metric="mkvt_answer_exact", generation_length="reference_length",
        max_new_tokens=2, context_limit=4, device="cpu")
    assert result["score"] == 0.0


def test_jsonl_unicode_line_separator_survives_prepare_merge_and_eval(tmp_path):
    from needle_task.slm.data import ExampleCorpus
    from needle_task.slm.evaluate import _records
    from needle_task.slm.mix import merge_examples
    from needle_task.slm.prepare import prepare_supervised_jsonl

    source=tmp_path/'unicode.jsonl'
    source.write_text(json.dumps({'id':'one','task':'mkvt','prompt':'A\u2028B','completion':'C'},ensure_ascii=False)+'\n')
    prepared=tmp_path/'prepared'
    prepare_supervised_jsonl(source,prepared,format='text',tokenizer_name='tiny',
        tokenizer_revision='v1',split='train',prompt_add_special_tokens=False,
        completion_add_special_tokens=False,tokenizer=TinyTokenizer())
    assert len(_records(ExampleCorpus(prepared,verify=True)))==1
    mixed=tmp_path/'mixed'
    merge_examples([prepared],mixed,shuffle=False,seed=100)
    assert _records(ExampleCorpus(mixed,verify=True))[0]['prompt']=='A\u2028B'
