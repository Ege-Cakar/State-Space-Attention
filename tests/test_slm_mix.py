"""Explicit, unweighted mixing of prepared supervised SLM corpora."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def prepare(path, rows, *, tokenizer="symbols", revision="v1", vocab=16):
    from needle_task.slm.prepare import prepare_supervised_jsonl

    source = path.with_suffix(".jsonl")
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    prepare_supervised_jsonl(source, path, format="tokens", tokenizer_name=tokenizer,
        tokenizer_revision=revision, split="train", vocab_size=vocab)
    return path


def metadata(root):
    return [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]


def test_merge_examples_preserves_explicit_source_and_row_order_once(tmp_path):
    from needle_task.slm.data import ExampleCorpus
    from needle_task.slm.mix import merge_examples

    first = prepare(tmp_path / "first", [
        {"id": "a", "input_ids": [1, 2], "labels": [-100, 2]},
        {"id": "b", "input_ids": [3, 4], "labels": [-100, 4]},
    ])
    second = prepare(tmp_path / "second", [
        {"id": "c", "input_ids": [5, 6], "labels": [-100, 6]},
    ])
    sources = [ExampleCorpus(first), ExampleCorpus(second)]
    manifest = merge_examples([first, second], tmp_path / "mixed", shuffle=False, seed=17)
    mixed = ExampleCorpus(tmp_path / "mixed", verify=True)

    assert mixed.tokens.tolist() == [1, 2, 3, 4, 5, 6]
    assert [row["id"] for row in metadata(tmp_path / "mixed")] == ["a", "b", "c"]
    assert manifest["provenance"]["sources"] == [
        {"path": str(path.resolve()), "identity": corpus.identity,
         "examples": corpus.manifest["examples"]}
        for path, corpus in zip((first, second), sources)]
    assert manifest["provenance"]["mix_policy"] == {
        "shuffle": False, "seed": 17, "weighting": "each_example_once",
        "source_order": "explicit"}


def test_merge_examples_shuffle_is_seeded_and_preserves_every_record(tmp_path):
    from needle_task.slm.mix import merge_examples

    sources = [prepare(tmp_path / name, [{"id": name, "input_ids": ids,
        "labels": [-100, ids[1]]}]) for name, ids in
        (("a", [1, 2]), ("b", [3, 4]), ("c", [5, 6]), ("d", [7, 8]))]
    merge_examples(sources, tmp_path / "one", shuffle=True, seed=7)
    merge_examples(sources, tmp_path / "two", shuffle=True, seed=7)
    one, two = metadata(tmp_path / "one"), metadata(tmp_path / "two")
    assert [row["id"] for row in one] == ["d", "b", "a", "c"]
    assert one == two


def test_merge_examples_rejects_hidden_weighting_and_incompatible_tokenizers(tmp_path):
    from needle_task.slm.mix import merge_examples

    first = prepare(tmp_path / "first", [{"input_ids": [1, 2], "labels": [-100, 2]}])
    other = prepare(tmp_path / "other", [{"input_ids": [1, 2], "labels": [-100, 2]}],
                    revision="v2")
    with pytest.raises(ValueError, match="Duplicate source"):
        merge_examples([first, first], tmp_path / "duplicate", shuffle=False, seed=1)
    with pytest.raises(ValueError, match="tokenizer"):
        merge_examples([first, other], tmp_path / "incompatible", shuffle=False, seed=1)
    with pytest.raises(ValueError, match="shuffle.*explicit"):
        merge_examples([first], tmp_path / "bad-policy", shuffle=None, seed=1)


def test_merge_preserves_full_ruler_task_metadata(tmp_path):
    from needle_task.slm.evaluate import _records
    from needle_task.slm.data import ExampleCorpus
    from needle_task.slm.mix import merge_examples
    from needle_task.slm.prepare import RULER_TASKS

    sources = [prepare(tmp_path / task, [{"task": task, "id": task,
        "input_ids": [1, 2], "labels": [-100, 2]}]) for task in RULER_TASKS]
    merge_examples(sources, tmp_path / "full-ruler", shuffle=True, seed=19)
    rows = _records(ExampleCorpus(tmp_path / "full-ruler", verify=True))
    assert len(rows) == 13 and {row["task"] for row in rows} == set(RULER_TASKS)


def test_phase_balance_preserves_every_source_in_both_phases(tmp_path):
    from collections import Counter
    from needle_task.slm.mix import merge_examples
    sources = [prepare(tmp_path/name, [{'id':f'{name}-{i}', 'task':name,
        'input_ids':[1,2], 'labels':[-100,2]} for i in range(n)]) for name,n in [('a',10),('b',15)]]
    manifest = merge_examples(sources,tmp_path/'mixed',shuffle=True,seed=100,phase_fraction=.4)
    rows = metadata(tmp_path/'mixed')
    assert len({row['id'] for row in rows}) == 25
    assert Counter(row['task'] for row in rows[:10]) == {'a':4,'b':6}
    assert Counter(row['task'] for row in rows[10:]) == {'a':6,'b':9}
    assert manifest['provenance']['mix_policy']['phase_fraction'] == .4
    with pytest.raises(ValueError,match='exact'):
        merge_examples(sources,tmp_path/'bad',shuffle=True,seed=100,phase_fraction=.3)
