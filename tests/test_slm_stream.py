import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from needle_task.slm.stream import prepare_stream
from needle_task.slm.data import TokenCorpus


def test_stream_resume_replays_order_and_discards_uncommitted_tail(tmp_path):
    import json
    class Tokenizer:
        vocab_size, bos_token_id, eos_token_id = 32, 30, 31
        def encode(self, text, add_special_tokens):
            if text == 'fail':
                raise RuntimeError('interrupted')
            return list(map(int, text.split()))
    spec = dict(dataset='fixture', dataset_revision='a'*40, split='train', tokenizer='fixture',
        tokenizer_revision='b'*40, text_field='text', add_bos_token=False, add_eos_token=False,
        total_content_tokens=8, skip_documents=0, shuffle_buffer=0, seed=100)
    rows = [{'text':'1 2 3'}, {'text':'4 5'}, {'text':'6 7 8 9'}]
    with pytest.raises(RuntimeError, match='interrupted'):
        prepare_stream(tmp_path/'cut', spec, rows=rows[:2]+[{'text':'fail'}], tokenizer=Tokenizer(), batch_documents=1)
    state = json.loads((tmp_path/'cut/preparation.json').read_text())
    assert state['tokens'] == 5
    with (tmp_path/'cut/tokens.bin').open('ab') as stream:
        stream.write(b'broken tail')
    with (tmp_path/'cut/offsets.bin').open('ab') as stream:
        stream.write(b'broken tail')
    with (tmp_path/'cut/content_offsets.bin').open('ab') as stream:
        stream.write(b'broken tail')
    with pytest.raises(ValueError, match='identity'):
        prepare_stream(tmp_path/'cut', dict(spec, seed=101), rows=rows, tokenizer=Tokenizer(), resume=True)
    progress = tmp_path/'cut/progress'
    def replay():
        import os
        for row in rows:
            progress.touch(); os.utime(progress, (1, 1))
            yield row
            assert progress.stat().st_mtime > 1
    with pytest.raises(SystemExit) as stopped:
        prepare_stream(tmp_path/'cut', spec, rows=replay(), tokenizer=Tokenizer(), resume=True,
                       batch_documents=1, stop_check=lambda: True)
    assert stopped.value.code == 75
    assert json.loads((tmp_path/'cut/preparation.json').read_text()) == state
    prepare_stream(tmp_path/'cut', spec, rows=replay(), tokenizer=Tokenizer(), resume=True, batch_documents=1)
    result = prepare_stream(tmp_path/'cut', spec, rows=rows, tokenizer=Tokenizer(), resume=True, batch_documents=2)
    full = prepare_stream(tmp_path/'full', spec, rows=rows, tokenizer=Tokenizer(), batch_documents=1)
    assert result == full
    assert TokenCorpus(tmp_path/'cut', verify=True).tokens.tolist() == list(range(1,9))
    assert (tmp_path/'cut/content_offsets.bin').read_bytes() == (tmp_path/'full/content_offsets.bin').read_bytes()


def test_preparation_stop_and_zero_step_initialization_resume(tmp_path):
    class Tokenizer:
        vocab_size, bos_token_id, eos_token_id = 32, 30, 31
        def encode(self, text, add_special_tokens):
            return [1,2]
    spec = dict(dataset='fixture', dataset_revision='a'*40, split='train', tokenizer='fixture',
        tokenizer_revision='b'*40, text_field='text', add_bos_token=False, add_eos_token=False,
        total_content_tokens=4, skip_documents=0, shuffle_buffer=0, seed=100)
    root=tmp_path/'run'; root.mkdir(); (root/'tokens.bin').touch()
    with pytest.raises(SystemExit) as stopped:
        prepare_stream(root,spec,rows=[{'text':'a'}]*2,tokenizer=Tokenizer(),resume=True,
                       batch_documents=1,stop_check=lambda: True)
    assert stopped.value.code == 75
    (root/'tokens.bin').write_bytes(b'')
    with pytest.raises(ValueError,match='truncated'):
        prepare_stream(root,spec,rows=[{'text':'a'}]*2,tokenizer=Tokenizer(),resume=True)


def test_stream_exact_budget_and_source_exhaustion(tmp_path):
    class Tokenizer:
        vocab_size, bos_token_id, eos_token_id = 32, 30, 31
        def encode(self,text,add_special_tokens):
            return list(map(int,text.split()))
    metadata=dict(dataset='fixture',dataset_revision='a'*40,split='train',
                  tokenizer='fixture',tokenizer_revision='b'*40,text_field='text',
                  add_bos_token=False,add_eos_token=False,total_content_tokens=5,
                  skip_documents=1,shuffle_buffer=0,seed=9)
    rows=[{'text':'7 8'}, {'text':'1 2 3'}, {'text':'4 5 6'}]
    manifest=prepare_stream(tmp_path/'data',metadata,rows=rows,tokenizer=Tokenizer())
    assert TokenCorpus(tmp_path/'data').tokens.tolist()==[1,2,3,4,5]
    assert manifest['provenance']['last_document_truncated']
    with pytest.raises(ValueError,match='exhausted'):
        prepare_stream(tmp_path/'short',dict(metadata,total_content_tokens=7),rows=rows,tokenizer=Tokenizer())
    with pytest.raises(ValueError,match='revision'):
        prepare_stream(tmp_path/'mutable',dict(metadata,dataset_revision='main'),rows=rows,tokenizer=Tokenizer())


class RawTokenizer:
    vocab_size, bos_token_id, eos_token_id = 32, 30, 31

    def __call__(self, texts, *, add_special_tokens):
        assert add_special_tokens is False
        return {'input_ids': [list(map(int, text.split())) for text in texts]}


def token_spec(**changes):
    return dict(dict(dataset='fixture', dataset_revision='a'*40, split='train', tokenizer='fixture',
        tokenizer_revision='b'*40, text_field='text', add_bos_token=True, add_eos_token=True,
        total_content_tokens=4, skip_documents=0, shuffle_buffer=0, seed=100), **changes)


@pytest.mark.parametrize('bos,eos,expected', [
    (True, True, [30,1,2,31,30,3,4,31]), (True, False, [30,1,2,30,3,4]),
    (False, True, [1,2,31,3,4,31]), (False, False, [1,2,3,4])])
def test_explicit_document_tokens_override_tokenizer_defaults(tmp_path, bos, eos, expected):
    spec = token_spec(add_bos_token=bos, add_eos_token=eos)
    result = prepare_stream(tmp_path, spec, rows=[{'text':'1 2'}, {'text':'3 4'}], tokenizer=RawTokenizer())
    assert TokenCorpus(tmp_path, verify=True).tokens.tolist() == expected
    assert result['tokens'] == len(expected) and result['content_tokens'] == 4
    assert not result['provenance']['last_document_truncated']


def test_document_tokens_resume_and_exact_cutoff(tmp_path):
    import json, numpy as np
    rows = [{'text':'1 2'}, {'text':'3 4'}]; spec = token_spec(total_content_tokens=3)
    with pytest.raises(SystemExit) as stopped:
        prepare_stream(tmp_path/'cut', spec, rows=rows, tokenizer=RawTokenizer(),
                       batch_documents=1, stop_check=lambda: True)
    assert stopped.value.code == 75
    state = json.loads((tmp_path/'cut/preparation.json').read_text())
    assert (state['tokens'], state['content_tokens']) == (4, 2)
    result = prepare_stream(tmp_path/'cut', spec, rows=rows, tokenizer=RawTokenizer(), resume=True)
    full = prepare_stream(tmp_path/'full', spec, rows=rows, tokenizer=RawTokenizer())
    assert result == full and result['provenance']['last_document_truncated']
    assert TokenCorpus(tmp_path/'cut', verify=True).tokens.tolist() == [30,1,2,31,30,3,31]
    assert np.fromfile(tmp_path/'cut/content_offsets.bin', dtype='<u8').tolist() == [0,2,3]


def test_content_budget_excludes_special_ids_inside_text_and_retains_final_eos(tmp_path):
    import json, numpy as np
    rows = [{'text':'30 1 31 2 30'}, {'text':'3 31 4'}]
    result = prepare_stream(tmp_path, token_spec(total_content_tokens=3), rows=rows,
                            tokenizer=RawTokenizer())
    assert TokenCorpus(tmp_path, verify=True).tokens.tolist() == [30,30,1,31,2,30,31,30,3,31]
    assert np.fromfile(tmp_path/'content_offsets.bin', dtype='<u8').tolist() == [0,2,3]
    assert result['tokens'] == 10 and result['content_tokens'] == 3
    assert result['provenance']['content_token_excluded_ids'] == [30,31]
    assert result['provenance']['last_document_truncated']
    state = json.loads((tmp_path/'preparation.json').read_text())
    assert state['tokens'] == 10 and state['content_tokens'] == 3 and state['documents'] == 2


def test_content_identity_rejects_legacy_budget_and_requires_exclusion_ids(tmp_path):
    class MissingEOS(RawTokenizer):
        eos_token_id = None
    with pytest.raises(ValueError, match='settings'):
        prepare_stream(tmp_path/'legacy', dict(token_spec(), total_tokens=4),
                       rows=[{'text':'1'}], tokenizer=RawTokenizer())
    with pytest.raises(ValueError, match='eos token ID'):
        prepare_stream(tmp_path/'missing', token_spec(add_eos_token=False),
                       rows=[{'text':'1'}], tokenizer=MissingEOS())


@pytest.mark.parametrize('change,text', [({'vocab_size':65537}, '1'),
    ({'bos_token_id':None}, '1'), ({'eos_token_id':32}, '1'), ({}, '32'), ({}, '-1')])
def test_invalid_vocabulary_and_document_ids_are_rejected(tmp_path, change, text):
    tokenizer = RawTokenizer()
    for key, value in change.items():
        setattr(tokenizer, key, value)
    with pytest.raises(ValueError, match='vocab|token'):
        prepare_stream(tmp_path, token_spec(), rows=[{'text':text}], tokenizer=tokenizer)


def test_prepare_launcher_uses_progress_and_committed_tokens(tmp_path, monkeypatch):
    import json
    import sys
    from needle_task.slm import launch
    output = tmp_path/'corpus'; output.mkdir()
    (output/'progress').touch()
    (output/'preparation.json').write_text(json.dumps({'tokens':123}))
    config = tmp_path/'spec.json'; config.write_text('{}')
    calls = []
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setattr(sys, 'argv', ['launch', 'prepare', '--config', str(config), '--output', str(output)])
    monkeypatch.setattr(launch, 'supervise', lambda command, heartbeat, stop, **kw: calls.append(heartbeat) or 0)
    with pytest.raises(SystemExit) as ended:
        launch.main()
    assert ended.value.code == 0 and calls == [output/'progress']
    assert json.loads((tmp_path/'operations/corpus/last_exit.json').read_text())['step'] == 123
