"""Observe native greedy generation; score all tokens, records, roles and ages."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
from needle_task.slm import evaluate
from needle_task.slm.data import ExampleCorpus, atomic_json, file_hash
from needle_task.slm.mix import _records


def summarize(rows, predictions, references):
    if not len(rows) == len(predictions) == len(references):
        raise ValueError('Incomplete generated evaluation')
    contexts = defaultdict(lambda: dict(examples=0, tokens=0, correct_tokens=0,
                                       records=0, correct_records=0, whole_exact=0))
    roles = defaultdict(lambda: dict(tokens=0, correct_tokens=0, records=0, correct_records=0))
    ages = defaultdict(lambda: dict(tokens=0, correct_tokens=0, records=0, correct_records=0))
    for row, pred, ref in zip(rows, predictions, references):
        if row['task'] != 'selective_memory' or len(pred) != 44 or len(ref) != 44 or len(row['output_records']) != 4:
            raise ValueError('Expected four 11-token records: 44 answer tokens')
        key = str(row['total_length']); group = contexts[key]
        group['examples'] += 1; group['whole_exact'] += pred == ref
        for i, record in enumerate(row['output_records']):
            start = 11*i; guess, target = pred[start:start+11], ref[start:start+11]
            if record['source_end'] - record['source_start'] != 11:
                raise ValueError('Source record must contain 11 value tokens')
            age = row['prompt_length'] - record['source_end']
            if age < 0:
                raise ValueError('Source record extends past the prompt')
            for bucket in (group, roles[key+'/'+record['role']], ages[key+('/lt576' if age < 576 else '/ge576')]):
                bucket['tokens'] += 11; bucket['correct_tokens'] += sum(a == b for a, b in zip(guess, target))
                bucket['records'] += 1; bucket['correct_records'] += guess == target
    return dict(context=dict(contexts), role=dict(roles), source_age=dict(ages))


def main():
    split = sys.argv.index('--'); parser = argparse.ArgumentParser()
    parser.add_argument('--sidecar', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args(sys.argv[1:split]); argv = sys.argv[split+1:]
    corpus = ExampleCorpus(args.data, verify=True); rows = _records(corpus)
    refs = [corpus.labels[int(a)+r['prompt_length']:int(b)].tolist()
            for r, a, b in zip(rows, corpus.offsets[:-1], corpus.offsets[1:])]
    score, write = evaluate.score_predictions, evaluate.atomic_json; predictions = []
    def observed(metric, guesses, references, **kwargs):
        if metric!='selective_memory_exact' or references!=refs:raise ValueError('Sidecar scoring contract differs')
        result=score(metric,guesses,references,**kwargs)
        predictions[:]=guesses
        return result
    def publish(path, result):
        groups = summarize(rows, predictions, refs)
        if sum(g['whole_exact'] for g in groups['context'].values()) / len(rows) != result['score']:
            raise ValueError('Component counts disagree with native whole-answer exact')
        write(path, result)
        atomic_json(args.sidecar, dict(primary_metric='generated_token_accuracy', groups=groups,
            benchmark=rows[0]['benchmark'], corpus_identity=corpus.identity,
            official_result_sha256=file_hash(path), source_age_unit='tokens from source end to answer start',
            decoding='native greedy reference-token-length; same forward calls as main evaluation'))
    evaluate.score_predictions = observed; evaluate.atomic_json = publish
    try:
        sys.argv = [sys.argv[0], *argv]; evaluate.main()
    finally:
        evaluate.score_predictions = score; evaluate.atomic_json = write


if __name__ == '__main__':
    main()
