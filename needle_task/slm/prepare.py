"""Prepare explicit local JSONL sources as hashed, restartable SLM corpora."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from .data import atomic_json, file_hash, write_corpus, write_examples


RULER_TASKS = (
    'niah_single_1', 'niah_single_2', 'niah_single_3', 'niah_multikey_1',
    'niah_multikey_2', 'niah_multikey_3', 'niah_multivalue', 'niah_multiquery',
    'vt', 'cwe', 'fwe', 'qa_1', 'qa_2')
RULER_METRICS = {task: ('ruler_string_match_part' if task.startswith('qa_')
                         else 'ruler_string_match_all') for task in RULER_TASKS}


def _required(name, value):
    if value is None or isinstance(value, str) and not value:
        raise ValueError(f'{name} is required')
    return value


def _jsonl(path):
    with Path(path).open() as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f'Invalid JSON on line {number}') from error
            if not isinstance(row, dict):
                raise ValueError(f'JSONL row {number} must be an object')
            yield row


def _source(path):
    path = Path(path)
    rows = sum(1 for line in path.open() if line.strip())
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size,
            'sha256': file_hash(path), 'rows': rows}


def _tokenizer(name, revision, tokenizer):
    _required('tokenizer_name', name); _required('tokenizer_revision', revision)
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    size = getattr(tokenizer, 'vocab_size', None)
    if not isinstance(size, int):
        size = len(tokenizer)
    return tokenizer, size, {'name': name, 'revision': revision, 'vocab_size': size}


def prepare_lm_jsonl(source, output, *, tokenizer_name, tokenizer_revision, text_field,
                     split, add_special_tokens, tokenizer=None):
    """Tokenize one text field per JSONL row without shuffling or implicit packing."""
    _required('text_field', text_field); _required('split', split)
    if not isinstance(add_special_tokens, bool):
        raise ValueError('add_special_tokens must be explicit')
    tokenizer, vocab_size, identity = _tokenizer(tokenizer_name, tokenizer_revision, tokenizer)
    provenance = {'format': 'lm-text-jsonl', 'split': split, 'source': _source(source),
                  'tokenizer': identity,
                  'policy': {'text_field': text_field,
                             'add_special_tokens': add_special_tokens}}

    def documents():
        for row in _jsonl(source):
            text = row.get(text_field)
            if not isinstance(text, str):
                raise ValueError(f'Every row needs string field {text_field!r}')
            yield tokenizer.encode(text, add_special_tokens=add_special_tokens)

    return write_corpus(output, documents(), vocab_size=vocab_size, provenance=provenance)


def _map_spans(spans, prompt, offsets):
    if not isinstance(spans, list):
        raise ValueError('source_spans must be a list')
    mapped = []
    for span in spans:
        if not isinstance(span, dict) or span.get('unit') != 'char':
            raise ValueError("Text source spans require explicit unit='char'")
        start, end = span.get('start'), span.get('end')
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(prompt):
            raise ValueError('Invalid half-open character source span')
        tokens = [i for i, (a, b) in enumerate(offsets) if b > a and b > start and a < end]
        if not tokens:
            raise ValueError('Character source span maps to no subword tokens')
        extra = {k: v for k, v in span.items() if k not in {'start', 'end', 'unit'}}
        mapped.append({**extra, 'start': min(tokens), 'end': max(tokens) + 1, 'unit': 'token',
                       'char_start': start, 'char_end': end})
    return mapped


def _validate_token_spans(spans, length):
    if not isinstance(spans, list):
        raise ValueError('source_spans must be a list')
    for span in spans:
        if not isinstance(span, dict) or span.get('unit') != 'token':
            raise ValueError("Tokenized source spans require explicit unit='token'")
        start, end = span.get('start'), span.get('end')
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= length:
            raise ValueError('Invalid half-open token source span')
    return spans


def _text_row(row, tokenizer, prompt_special, completion_special,
              prompt_field='prompt', completion_field='completion'):
    prompt, completion = row.get(prompt_field), row.get(completion_field)
    if not isinstance(prompt, str) or not isinstance(completion, str):
        raise ValueError(f'Rows need string {prompt_field!r} and {completion_field!r} fields')
    spans = row.get('source_spans')
    if spans is None:
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=prompt_special)
        mapped = None
    else:
        encoded = tokenizer(prompt, add_special_tokens=prompt_special, return_offsets_mapping=True)
        prompt_ids = list(encoded['input_ids'])
        mapped = _map_spans(spans, prompt, encoded['offset_mapping'])
    completion_ids = tokenizer.encode(completion, add_special_tokens=completion_special)
    if not prompt_ids or not completion_ids:
        raise ValueError('Prompt and completion must each produce at least one token')
    metadata = {**row, 'prompt_length': len(prompt_ids)}
    if mapped is not None:
        metadata['source_spans'] = mapped
    return {'input_ids': prompt_ids + completion_ids,
            'labels': [-100] * len(prompt_ids) + completion_ids}, metadata


def _token_row(row, vocab_size):
    ids, labels = row.get('input_ids'), row.get('labels')
    if not isinstance(ids, list) or not isinstance(labels, list) or len(ids) != len(labels):
        raise ValueError('Token rows require same-length input_ids and labels lists')
    if not ids or any(type(x) is not int for x in ids + labels):
        raise ValueError('Token ids and labels must be integer lists')
    valid = [i for i, label in enumerate(labels) if label != -100]
    if not valid:
        raise ValueError('Token rows require supervised labels')
    if labels[0] != -100:
        raise ValueError('The first label must be -100')
    if any(x < 0 or x >= vocab_size for x in ids) or any(labels[i] < 0 or labels[i] >= vocab_size for i in valid):
        raise ValueError('Token outside the declared vocabulary')
    metadata = {**row, 'prompt_length': valid[0]}
    if 'source_spans' in row:
        metadata['source_spans'] = _validate_token_spans(row['source_spans'], len(ids))
    if 'query_indices' in row:
        indices = row['query_indices']
        if (not isinstance(indices, list) or not indices or any(type(i) is not int for i in indices)
                or len(set(indices)) != len(indices) or any(not 0 < i < len(ids) for i in indices)):
            raise ValueError('query_indices must be unique in-range token positions after position zero')
    return {'input_ids': ids, 'labels': labels}, metadata


def _write_supervised(output, rows, *, vocab_size, provenance):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile('w', dir=output.parent, delete=False)
    temporary = Path(handle.name)

    def examples():
        for example, metadata in rows:
            handle.write(json.dumps(metadata, ensure_ascii=False, separators=(',', ':')) + '\n')
            yield example

    try:
        with handle:
            manifest = write_examples(output, examples(), vocab_size=vocab_size,
                                      provenance=provenance)
        records = output / 'records.jsonl'
        os.replace(temporary, records)
        manifest['records'] = {'path': records.name, 'bytes': records.stat().st_size,
                               'sha256': file_hash(records), 'format': 'jsonl'}
        atomic_json(output / 'manifest.json', manifest)
        return manifest
    finally:
        temporary.unlink(missing_ok=True)


def prepare_supervised_jsonl(source, output, *, format, tokenizer_name,
                             tokenizer_revision, split, prompt_add_special_tokens=None,
                             completion_add_special_tokens=None, vocab_size=None, tokenizer=None):
    """Prepare text prompt/completion rows or integer-native supervised rows."""
    _required('split', split); _required('tokenizer_name', tokenizer_name)
    _required('tokenizer_revision', tokenizer_revision)
    if format not in {'text', 'tokens'}:
        raise ValueError("format must be 'text' or 'tokens'")
    policy = {'format': format}
    if format == 'text':
        if not isinstance(prompt_add_special_tokens, bool) or not isinstance(completion_add_special_tokens, bool):
            raise ValueError('Prompt and completion special-token policies must be explicit')
        tokenizer, vocab_size, identity = _tokenizer(tokenizer_name, tokenizer_revision, tokenizer)
        policy |= {'prompt_add_special_tokens': prompt_add_special_tokens,
                   'completion_add_special_tokens': completion_add_special_tokens,
                   'prompt_field': 'prompt', 'completion_field': 'completion'}
        rows = (_text_row(row, tokenizer, prompt_add_special_tokens,
                          completion_add_special_tokens) for row in _jsonl(source))
    else:
        if not isinstance(vocab_size, int):
            raise ValueError('vocab_size is required for tokenized rows')
        identity = {'name': tokenizer_name, 'revision': tokenizer_revision,
                    'vocab_size': vocab_size}
        rows = (_token_row(row, vocab_size) for row in _jsonl(source))
    provenance = {'format': 'supervised-jsonl', 'split': split, 'source': _source(source),
                  'tokenizer': identity, 'policy': policy}
    return _write_supervised(output, rows, vocab_size=vocab_size, provenance=provenance)


def _completion(outputs, format, delimiter):
    if len(outputs) == 1 or format == 'first':
        return outputs[0]
    if format is None:
        raise ValueError('completion_format is required when RULER outputs has multiple answers')
    if format == 'json':
        return json.dumps(outputs, ensure_ascii=False)
    if format == 'newline':
        return '\n'.join(outputs)
    if format == 'delimiter':
        if not isinstance(delimiter, str) or not delimiter:
            raise ValueError('completion_delimiter is required for delimiter format')
        return delimiter.join(outputs)
    raise ValueError("completion_format must be 'json', 'newline', or 'delimiter'")


def prepare_ruler_jsonl(source, output, *, task, tokenizer_name, tokenizer_revision, split,
                        prompt_add_special_tokens, completion_add_special_tokens,
                        completion_format=None, completion_delimiter=None,
                        answer_prefix_policy=None, tokenizer=None):
    """Import one official RULER JSONL task while retaining its scoring metadata."""
    if task not in RULER_TASKS:
        raise ValueError(f'Unknown official RULER task: {task}')
    if not isinstance(prompt_add_special_tokens, bool) or not isinstance(completion_add_special_tokens, bool):
        raise ValueError('Prompt and completion special-token policies must be explicit')
    if completion_format not in {None, 'json', 'newline', 'delimiter', 'first'}:
        raise ValueError("completion_format must be 'json', 'newline', or 'delimiter'")
    if completion_format == 'first' and not task.startswith('qa_'):
        raise ValueError('First-answer supervision is only valid for QA alias lists')
    if completion_format == 'delimiter' and (not isinstance(completion_delimiter, str)
                                               or not completion_delimiter):
        raise ValueError('completion_delimiter is required for delimiter format')
    if answer_prefix_policy not in {None, 'append', 'ignore'}:
        raise ValueError("answer_prefix_policy must be 'append' or 'ignore'")
    tokenizer, vocab_size, identity = _tokenizer(tokenizer_name, tokenizer_revision, tokenizer)

    def converted():
        for row in _jsonl(source):
            row_task = row.get('task', task)
            if row_task != task:
                raise ValueError(f'RULER row task {row_task!r} does not match {task!r}')
            identifier = row.get('id', row.get('index'))
            outputs = row.get('outputs')
            if identifier is None or not isinstance(row.get('input'), str):
                raise ValueError('RULER rows require input and id (or index)')
            if not isinstance(outputs, list) or not outputs or any(not isinstance(x, str) for x in outputs):
                raise ValueError('RULER outputs must be a nonempty list of strings')
            prefix = row.get('answer_prefix', '')
            if not isinstance(prefix, str):
                raise ValueError('RULER answer_prefix must be a string')
            if prefix and answer_prefix_policy is None:
                raise ValueError('Nonempty RULER answer_prefix requires answer_prefix_policy')
            prompt = row['input']
            if prefix and answer_prefix_policy == 'append' and not prompt.endswith(prefix):
                prompt += prefix
            normalized = {**row, 'id': identifier, 'task': task,
                          'training_prompt': prompt,
                          'completion': _completion(outputs, completion_format,
                                                    completion_delimiter)}
            yield _text_row(normalized, tokenizer, prompt_add_special_tokens,
                            completion_add_special_tokens, 'training_prompt', 'completion')

    provenance = {
        'format': 'official-ruler-jsonl', 'split': _required('split', split),
        'source': _source(source), 'tokenizer': identity, 'ruler_task': task,
        'ruler_metric': RULER_METRICS[task],
        'policy': {'prompt_add_special_tokens': prompt_add_special_tokens,
                   'completion_add_special_tokens': completion_add_special_tokens,
                   'completion_format': completion_format,
                   'completion_delimiter': completion_delimiter,
                   'answer_prefix': answer_prefix_policy}}
    return _write_supervised(output, converted(), vocab_size=vocab_size, provenance=provenance)


def _common(parser):
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--split', required=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    lm = commands.add_parser('lm'); _common(lm)
    lm.add_argument('--text-field', required=True)
    lm.add_argument('--add-special-tokens', action=argparse.BooleanOptionalAction, default=None)
    supervised = commands.add_parser('supervised'); _common(supervised)
    supervised.add_argument('--format', choices=('text', 'tokens'), required=True)
    supervised.add_argument('--vocab-size', type=int)
    supervised.add_argument('--prompt-add-special-tokens', action=argparse.BooleanOptionalAction, default=None)
    supervised.add_argument('--completion-add-special-tokens', action=argparse.BooleanOptionalAction, default=None)
    ruler = commands.add_parser('ruler'); _common(ruler)
    ruler.add_argument('--task', choices=RULER_TASKS, required=True)
    ruler.add_argument('--completion-format', choices=('json', 'newline', 'delimiter', 'first'))
    ruler.add_argument('--completion-delimiter')
    ruler.add_argument('--answer-prefix-policy', choices=('append', 'ignore'))
    ruler.add_argument('--prompt-add-special-tokens', action=argparse.BooleanOptionalAction, default=None)
    ruler.add_argument('--completion-add-special-tokens', action=argparse.BooleanOptionalAction, default=None)
    args = vars(parser.parse_args(argv)); command = args.pop('command')
    args['tokenizer_name'] = args.pop('tokenizer'); args['tokenizer_revision'] = args.pop('revision')
    function = {'lm': prepare_lm_jsonl, 'supervised': prepare_supervised_jsonl,
                'ruler': prepare_ruler_jsonl}[command]
    print(json.dumps(function(**args), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
