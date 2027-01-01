"""Re-tokenize prepared supervised corpora for a reader with another tokenizer (the Qwen3 scorer retrofit).

The post-training corpora are tokenized with the 400M models' tokenizer. Each kept row is decoded to its prompt
text and its answer text (the full row's text minus the prompt's), both are tokenized with the target tokenizer
without special tokens, and the answer tokens are the labels. Rows keep their stored order and their record,
with prompt_length rewritten in target tokens. Nothing is truncated.

    python -m needle_task.slm.qwen_retrofit_data train --source S --output O [--fresh-manifest M --pilot P]
    python -m needle_task.slm.qwen_retrofit_data tests --suite SPECS.json --output O

train writes the RULER rows of training corpus S to O. With --fresh-manifest (the refinement data's
data_manifest.json) it first checks the freshness audit: an all-fresh corpus that is S, drawn new against the pilot
corpus P, tokenized with SOURCE_TOKENIZER, every audit check passed. tests writes every RULER test set of SPECS (a
list of evaluation specs) to O/<label>/ and O/tests.json: per label its path, identity, rows, longest row, metric,
max_new_tokens and the source context limit. A finished corpus is kept. Tokenizers: SOURCE_TOKENIZER from the Hugging
Face cache, Qwen3-1.7B-Base from the cache named by QWEN_CACHE_DIR (default: the Hugging Face cache).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from .data import ExampleCorpus, atomic_json, file_hash
from .prepare import RULER_TASKS, _jsonl, _write_supervised
from .qwen_full_context_eval import label

SOURCE_TOKENIZER = dict(name='mistralai/Mistral-7B-v0.1', revision='27d67f1b5f57dc0953326b2601d68371d40ea8da')


def retokenize(source, output, *, source_tokenizer, target_tokenizer, target_identity, vocab_size, tasks, split):
    """Write the rows of `source` whose task is in `tasks` as a corpus in the target tokenizer; returns its
    manifest with 'max_tokens' (the longest row) and 'task_examples' added to the provenance."""
    corpus = ExampleCorpus(source, verify=True); info = corpus.manifest['records']; records = corpus.root/info['path']
    if records.stat().st_size != info['bytes'] or file_hash(records) != info['sha256']:
        raise ValueError('Source record size/hash mismatch')
    tasks = set(tasks); stats = dict(max_tokens=0, task_examples={})

    def rows():
        count = 0
        for number, row in enumerate(_jsonl(records)):
            count += 1
            if row.get('task') not in tasks: continue
            a, b = int(corpus.offsets[number]), int(corpus.offsets[number + 1]); cut = row.get('prompt_length')
            ids, labels = np.array(corpus.tokens[a:b], dtype=np.int64), np.array(corpus.labels[a:b], dtype=np.int64)
            if type(cut) is not int or not 0 < cut < len(ids) or (labels[:cut] != -100).any() or (labels[cut:] != ids[cut:]).any():
                raise ValueError(f'Row {number} is not a prompt followed by a fully supervised answer')
            text, prompt = source_tokenizer.decode(ids.tolist()), source_tokenizer.decode(ids[:cut].tolist())
            if not text.startswith(prompt) or len(text) == len(prompt):
                raise ValueError(f'Row {number}: the prompt text is not a proper prefix of the row text')
            head = target_tokenizer.encode(prompt, add_special_tokens=False)
            tail = target_tokenizer.encode(text[len(prompt):], add_special_tokens=False)
            if not head or not tail: raise ValueError(f'Row {number}: empty prompt or answer after tokenization')
            stats['max_tokens'] = max(stats['max_tokens'], len(head) + len(tail))
            stats['task_examples'][row['task']] = stats['task_examples'].get(row['task'], 0) + 1
            yield (dict(input_ids=head + tail, labels=[-100]*len(head) + tail),
                   {**row, 'prompt_length': len(head), 'source_prompt_length': cut, 'source_row': number})
        if count != corpus.manifest['examples'] or set(stats['task_examples']) != tasks:
            raise ValueError('Source records do not cover the corpus or the requested tasks')
    source_provenance = corpus.manifest['provenance']
    provenance = dict(format='retokenized-supervised', split=split, tokenizer=target_identity, tasks=sorted(tasks),
                      source=dict(path=str(Path(source).resolve()), identity=corpus.identity,
                                  tokenizer=source_provenance.get('tokenizer') or source_provenance.get('embedding_tokenizer')),
                      policy=dict(prompt_add_special_tokens=False, completion_add_special_tokens=False))
    if 'ruler_metric' in source_provenance: provenance['ruler_metric'] = source_provenance['ruler_metric']
    manifest = _write_supervised(output, rows(), vocab_size=vocab_size, provenance=provenance)
    (Path(output)/'retokenization.json').write_text(json.dumps(stats, indent=2, sort_keys=True) + '\n')
    return dict(manifest, **stats)


def freshness_audit(manifest, source, pilot):
    fresh = json.loads(Path(manifest).read_text())
    if ((fresh['mode'], fresh['train_identity'], fresh['parent_joint_identity'])
            != ('all-fresh', ExampleCorpus(source, verify=True).identity, ExampleCorpus(pilot, verify=True).identity)
            or {k: fresh['tokenizer'][k] for k in SOURCE_TOKENIZER} != SOURCE_TOKENIZER
            or not fresh['audit'] or not all(v is True for v in fresh['audit'].values())):
        raise ValueError('Refinement corpus changed or did not pass its freshness audit')


def main(argv=None):
    from transformers import AutoConfig, AutoTokenizer
    from .qwen_retrofit import QWEN3_1P7B as q
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['train', 'tests']); p.add_argument('--output', required=True, type=Path)
    p.add_argument('--source'); p.add_argument('--fresh-manifest'); p.add_argument('--pilot'); p.add_argument('--suite')
    a = p.parse_args(argv)
    if a.command == 'train' and a.fresh_manifest: freshness_audit(a.fresh_manifest, a.source, a.pilot)
    cache = os.environ.get('QWEN_CACHE_DIR'); vocab = AutoConfig.from_pretrained(q['model'], revision=q['revision'], cache_dir=cache).vocab_size
    source = AutoTokenizer.from_pretrained(SOURCE_TOKENIZER['name'], revision=SOURCE_TOKENIZER['revision'])
    target = AutoTokenizer.from_pretrained(q['model'], revision=q['revision'], cache_dir=cache)

    def convert(src, out, tasks, split):
        if not (out/'retokenization.json').exists():
            if out.exists(): raise FileExistsError(f'Unfinished corpus, remove it first: {out}')
            retokenize(src, out, source_tokenizer=source, target_tokenizer=target, target_identity=dict(name=q['model'],
                       revision=q['revision'], vocab_size=vocab), vocab_size=vocab, tasks=tasks, split=split)
        corpus = ExampleCorpus(out, verify=True)
        return dict(path=str(out), identity=corpus.identity, examples=corpus.manifest['examples'],
                    **json.loads((out/'retokenization.json').read_text()))
    if a.command == 'train':
        return convert(a.source, a.output, RULER_TASKS, 'train')
    specs = [s for s in json.loads(Path(a.suite).read_text()) if s['kind'] == 'task' and s['protocol']['task'] in RULER_TASKS]
    tests = {label(s): dict(convert(s['data'], a.output/label(s), [s['protocol']['task']], 'test'), metric=s['metric'],
                            max_new_tokens=s['max_new_tokens'], source_context_limit=s['context_limit']) for s in specs}
    if len(tests) != 26: raise ValueError('Expected the 13 RULER tasks at two context lengths')
    atomic_json(a.output/'tests.json', dict(tests=tests))
    return tests


if __name__ == '__main__':
    main()
