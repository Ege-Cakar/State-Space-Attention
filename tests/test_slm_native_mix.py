"""Explicit native-ID bridges preserve supervision without claiming BPE encoding."""
import json

import numpy as np
import pytest

from needle_task.slm.data import ExampleCorpus, file_hash
from needle_task.slm.mix import main, merge_examples
from needle_task.slm.prepare import prepare_supervised_jsonl


EMBEDDING = {'name': 'text-tokenizer', 'revision': 'v1', 'vocab_size': 16}


class TextTokenizer:
    vocab_size = 16

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [{'a': 2, 'b': 3, 'c': 4}[c] for c in text]


def prepare(root, *, native=True, task='mqar', vocab=16, split='train'):
    source = root.with_suffix('.jsonl')
    row = ({'task': task, 'input_ids': [7, 8, 0, 0],
            'labels': [-100, -100, 7, 8], 'query_indices': [2, 3]} if native else
           {'task': 'mkvt', 'prompt': 'ab', 'completion': 'c'})
    source.write_text(json.dumps(row) + '\n')
    prepare_supervised_jsonl(source, root, format='tokens' if native else 'text',
        tokenizer_name='atomic-symbols' if native else EMBEDDING['name'],
        tokenizer_revision='native-v1' if native else EMBEDDING['revision'],
        split=split, vocab_size=vocab if native else None,
        **({} if native else dict(tokenizer=TextTokenizer(),
            prompt_add_special_tokens=False, completion_add_special_tokens=False)))
    return root


def contract(native):
    return dict(embedding_tokenizer=EMBEDDING,
                native_id_sources={str(native.resolve()): ExampleCorpus(native).identity})


def test_mixed_text_and_native_ids_preserve_bytes_and_honest_encoding_provenance(tmp_path):
    text = prepare(tmp_path/'text', native=False)
    native = prepare(tmp_path/'native')
    out = tmp_path/'mixed'
    manifest = merge_examples([text, native], out, shuffle=False, seed=7, **contract(native))
    for name in ('tokens.bin', 'labels.bin', 'records.jsonl'):
        assert (out/name).read_bytes() == (text/name).read_bytes() + (native/name).read_bytes()
    mixed = ExampleCorpus(out, verify=True)
    assert mixed.tokens.tolist() == [2, 3, 4, 7, 8, 0, 0]
    assert mixed.labels.tolist() == [-100, -100, 4, -100, -100, 7, 8]
    p = manifest['provenance']
    assert p['encoding_contract'] == 'native-id-identity-v1'
    assert p['tokenizer'] == {'name': 'mixed-encodings', 'revision': 'native-id-identity-v1', 'vocab_size': 16}
    assert p['embedding_tokenizer'] == EMBEDDING
    assert p['mix_policy']['native_id_mapping'] == 'identity'
    assert p['mix_policy']['native_id_sources'] == contract(native)['native_id_sources']
    assert [s['source_encoding'] for s in p['sources']] == ['embedding-tokenizer-ids', 'native-ids']
    assert [s['tokenizer']['name'] for s in p['sources']] == ['text-tokenizer', 'atomic-symbols']


def test_single_native_source_wrapper_preserves_eval_split_and_records(tmp_path):
    native = prepare(tmp_path/'native', split='validation')
    out = tmp_path/'wrapped'
    manifest = merge_examples([native], out, shuffle=False, seed=0, **contract(native))
    assert manifest['provenance']['sources'][0]['split'] == 'validation'
    for name in ('tokens.bin', 'labels.bin', 'offsets.bin', 'records.jsonl'):
        assert (out/name).read_bytes() == (native/name).read_bytes()


@pytest.mark.parametrize('fault,match', [
    ('missing_embedding', 'embedding_tokenizer'), ('missing_native', 'native_id_sources'),
    ('empty_native', 'native_id_sources'), ('incomplete_embedding', 'embedding_tokenizer'),
    ('unknown_source', 'Unknown native'), ('hash_mismatch', 'identity'),
    ('undeclared_source', 'tokenizer'), ('wrong_task', 'mqar'), ('wrong_vocab', 'vocabulary'),
])
def test_native_bridge_rejects_unverified_contracts(tmp_path, fault, match):
    native = prepare(tmp_path/'native', task='khop' if fault == 'wrong_task' else 'mqar',
                     vocab=17 if fault == 'wrong_vocab' else 16)
    sources, options = [native], contract(native)
    if fault == 'missing_embedding': options.pop('embedding_tokenizer')
    elif fault == 'missing_native': options.pop('native_id_sources')
    elif fault == 'empty_native': options['native_id_sources'] = {}
    elif fault == 'incomplete_embedding': options['embedding_tokenizer'] = {'name': 'text-tokenizer'}
    elif fault == 'unknown_source': options['native_id_sources'] = {str(tmp_path/'unknown'): 'a'*64}
    elif fault == 'hash_mismatch': options['native_id_sources'][str(native)] = 'a'*64
    elif fault == 'undeclared_source': sources.append(prepare(tmp_path/'undeclared'))
    with pytest.raises(ValueError, match=match):
        merge_examples(sources, tmp_path/'out', shuffle=False, seed=0, **options)


def test_native_bridge_validates_query_indices_even_with_matching_record_hash(tmp_path):
    native = prepare(tmp_path/'native')
    records = native/'records.jsonl'
    row = json.loads(records.read_text()); row['query_indices'] = [4]
    records.write_text(json.dumps(row) + '\n')
    manifest = json.loads((native/'manifest.json').read_text())
    manifest['records'].update(bytes=records.stat().st_size, sha256=file_hash(records))
    (native/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='query_indices'):
        merge_examples([native], tmp_path/'out', shuffle=False, seed=0, **contract(native))


@pytest.mark.parametrize('filename,dtype', [('tokens.bin', '<u2'), ('labels.bin', '<i4')])
def test_native_bridge_rejects_out_of_vocabulary_values_even_with_matching_hashes(tmp_path, filename, dtype):
    native = prepare(tmp_path/'native')
    path = native/filename
    values = np.fromfile(path, dtype=dtype); values[2] = 16; values.tofile(path)
    manifest = json.loads((native/'manifest.json').read_text())
    manifest['files'][filename]['sha256'] = file_hash(path)
    (native/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='outside.*vocabulary'):
        merge_examples([native], tmp_path/'out', shuffle=False, seed=0, **contract(native))


def test_native_bridge_cli_requires_exact_contract_fields(tmp_path, capsys):
    native = prepare(tmp_path/'native')
    path = tmp_path/'contract.json'; path.write_text(json.dumps(contract(native)))
    argv = ['--source', str(native), '--output', str(tmp_path/'out'),
            '--no-shuffle', '--seed', '0', '--encoding-contract', str(path)]
    main(argv)
    assert json.loads(capsys.readouterr().out)['provenance']['embedding_tokenizer'] == EMBEDDING
    path.write_text(json.dumps({**contract(native), 'remap': {}}))
    with pytest.raises(ValueError, match='encoding contract'):
        main(argv)


def test_cli_explicit_null_contract_cannot_silently_disable_native_validation(tmp_path):
    native = prepare(tmp_path/'native')
    path = tmp_path/'contract.json'
    path.write_text(json.dumps({'embedding_tokenizer': None, 'native_id_sources': None}))
    with pytest.raises(ValueError, match='encoding contract'):
        main(['--source', str(native), '--output', str(tmp_path/'out'),
              '--no-shuffle', '--seed', '0', '--encoding-contract', str(path)])
