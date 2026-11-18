"""Token-budget, provenance, and supervision contracts for the subword pipeline."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_corpus_cursor_no_repeat_no_drop_and_partial_batch(tmp_path):
    from needle_task.slm.data import TokenCorpus, write_corpus
    write_corpus(tmp_path, [[1, 2, 3], [4, 5, 6, 7, 8, 9]], vocab_size=16,
                 provenance={'tokenizer': 'fixture', 'split': 'train'})
    ds = TokenCorpus(tmp_path)
    ids, labels, mask = ds.batch(0, 2, 4, 7)
    assert ids.tolist() == [[1, 2, 3, 4], [5, 6, 7, 0]]
    assert labels.tolist() == [[-100, 2, 3, 4], [-100, 6, 7, -100]]
    assert mask.sum() == 7
    restored = TokenCorpus(tmp_path)
    ids, _, mask = restored.batch(7, 1, 4, 2)
    assert ids[mask].tolist() == [8, 9]
    with pytest.raises(ValueError, match='exhaust'):
        restored.batch(8, 1, 4, 2)


def test_bad_token_and_modified_data_rejected(tmp_path):
    from needle_task.slm.data import TokenCorpus, write_corpus
    with pytest.raises(ValueError, match='vocab'):
        write_corpus(tmp_path / 'bad', [[1, 16]], vocab_size=16, provenance={})
    write_corpus(tmp_path / 'ok', [[1, 2]], vocab_size=16, provenance={})
    with (tmp_path / 'ok' / 'tokens.bin').open('r+b') as f:
        f.write(b'\x03\x00')
    with pytest.raises(ValueError, match='hash'):
        TokenCorpus(tmp_path / 'ok', verify=True)


def test_supervised_corpus_preserves_answer_masks_and_cycles(tmp_path):
    from needle_task.slm.data import ExampleCorpus, write_examples
    rows = [{'input_ids': [1, 2, 3, 4], 'labels': [-100, -100, 3, 4]},
            {'input_ids': [5, 6, 7], 'labels': [-100, -100, 7]}]
    write_examples(tmp_path, rows, vocab_size=16, provenance={'family': 'mqar'})
    ds = ExampleCorpus(tmp_path)
    ids, labels, mask = ds.batch(1, 2, 4)
    assert ids.tolist() == [[5, 6, 7, 0], [1, 2, 3, 4]]
    assert labels.tolist() == [[-100, -100, 7, -100], [-100, -100, 3, 4]]
    assert mask.sum() == 7
    with pytest.raises(ValueError, match='context'):
        ds.batch(0, 1, 3)


def test_phase_and_partial_update_boundaries():
    from needle_task.slm.config import Schedule
    s = Schedule(total_tokens=30, max_steps=None, global_batch_tokens=16, soft_fraction=0.4)
    assert s.next_tokens(0) == 12
    assert s.next_tokens(12) == 16
    assert s.next_tokens(28) == 2
    assert s.phase(0)[0] == 'soft'
    assert s.phase(12) == ('hard', None)
    f = Schedule(total_tokens=None, max_steps=10, global_batch_tokens=16, soft_fraction=0.4)
    assert f.phase(3)[0] == 'soft'
    assert f.phase(4) == ('hard', None)
    with pytest.raises(ValueError):
        Schedule(total_tokens=None, max_steps=3, global_batch_tokens=16, soft_fraction=0.4)


def write_content_fixture(root, documents=None):
    import numpy as np
    from needle_task.slm.data import write_corpus, atomic_json, file_hash
    documents = documents if documents is not None else [[30, *range(1, 11), 31]]*5
    manifest = write_corpus(root, documents, vocab_size=32, provenance={'content_token_excluded_ids':[30,31]})
    counts = np.array([0, *np.cumsum([sum(t not in (30,31) for t in row) for row in documents])], dtype='<u8')
    path = root/'content_offsets.bin'; counts.tofile(path)
    manifest['content_tokens'] = int(counts[-1])
    manifest['files'][path.name] = dict(bytes=path.stat().st_size, sha256=file_hash(path))
    atomic_json(root/'manifest.json', manifest)
    return manifest


def test_content_offsets_count_special_ids_and_exact_boundaries(tmp_path):
    from needle_task.slm.data import TokenCorpus
    documents = [[30,1,30,2,31], [30,31], [30,3,4,31]]
    write_content_fixture(tmp_path, documents)
    corpus = TokenCorpus(tmp_path, verify=True)
    flat = sum(documents, [])
    for offset in range(len(flat)+1):
        assert corpus.content_count_at(offset) == sum(t not in (30,31) for t in flat[:offset])
    assert [corpus.input_offset_at_content(n) for n in range(5)] == [0,2,4,9,10]
    with pytest.raises(ValueError):
        corpus.input_offset_at_content(5)
    with pytest.raises(ValueError):
        corpus.content_count_at(len(flat)+1)


def test_content_update_plan_retains_eos_and_input_capacity(tmp_path):
    from needle_task.slm.data import TokenCorpus
    from needle_task.slm.config import Schedule
    write_content_fixture(tmp_path)
    corpus = TokenCorpus(tmp_path)
    schedule = Schedule(50, None, 16, .4)
    plan = schedule.input_endpoints(len(corpus.tokens), corpus.input_offset_at_content(schedule.soft_end))
    assert plan == (16,23,39,55,60)
    assert [corpus.content_count_at(end) for end in plan] == [13,20,32,46,50]
    assert max(b-a for a,b in zip((0,*plan),plan)) <= 16
    assert corpus.tokens[plan[-1]-1] == 31


def test_content_plan_avoids_a_single_token_update():
    from needle_task.slm.config import Schedule
    assert Schedule(50,None,16,.4).input_endpoints(66,33) == (16,31,33,49,64,66)
