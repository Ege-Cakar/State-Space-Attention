"""Observe native k-hop generation once; save per-hop test slices separately."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from needle_task.slm import evaluate
from needle_task.slm.data import ExampleCorpus,atomic_json,file_hash
from needle_task.slm.mix import _records


def summarize(rows,predictions,references,null_id):
    if len(rows)!=len(predictions) or len(rows)!=len(references):raise ValueError('Incomplete observed generation')
    groups=defaultdict(lambda:dict(examples=0,correct=0,tokens=0,correct_tokens=0,nonnull_tokens=0,correct_nonnull_tokens=0))
    for row,pred,ref in zip(rows,predictions,references):
        match=re.fullmatch(r'\^(\d+)([a-d]+)\?=',row['prompt'])
        if row['task']!='khop' or not match or len(pred)!=len(ref):raise ValueError('Unexpected k-hop output contract')
        group=groups[f'N{len(match[2])}/h{int(match[1])}'];group['examples']+=1;group['correct']+=pred==ref
        group['tokens']+=len(ref);group['correct_tokens']+=sum(a==b for a,b in zip(pred,ref))
        group['nonnull_tokens']+=sum(b!=null_id for b in ref)
        group['correct_nonnull_tokens']+=sum(a==b and b!=null_id for a,b in zip(pred,ref))
    return dict(sorted(groups.items()))


def main():
    split=sys.argv.index('--');parser=argparse.ArgumentParser();parser.add_argument('--sidecar',type=Path,required=True)
    parser.add_argument('--null-id',type=int,required=True)
    parser.add_argument('--data',type=Path,required=True);a=parser.parse_args(sys.argv[1:split]);argv=sys.argv[split+1:]
    corpus=ExampleCorpus(a.data,verify=True);rows=_records(corpus);refs=[]
    for row,start,end in zip(rows,corpus.offsets[:-1],corpus.offsets[1:]):refs.append(corpus.labels[int(start)+row['prompt_length']:int(end)].tolist())
    original=evaluate.score_predictions;original_write=evaluate.atomic_json;predictions=[]
    def observed(metric, guesses, references, **kwargs):
        if metric!='khop_whole_sequence_exact' or references!=refs:raise ValueError('Sidecar scoring contract differs')
        result=original(metric,guesses,references,**kwargs)
        predictions[:]=guesses
        return result
    def publish(path,result):
        groups=summarize(rows,predictions,refs,a.null_id)
        score=sum(g['correct'] for g in groups.values())/len(rows)
        if score!=result['score']:raise ValueError('Per-hop aggregation differs from official exact score')
        a.sidecar.parent.mkdir(parents=True,exist_ok=True)
        original_write(path,result)  # Native main's temporary staging file; final link happens after this hook.
        atomic_json(a.sidecar,dict(diagnostic='checkpoint-pinned k-hop readout; no checkpoint selection',
            primary_metric='generated_answer_token_accuracy',
            generated_token_accuracy=sum(g['correct_tokens'] for g in groups.values())/sum(g['tokens'] for g in groups.values()),
            generated_nonnull_token_accuracy=sum(g['correct_nonnull_tokens'] for g in groups.values())/sum(g['nonnull_tokens'] for g in groups.values()),
            whole_sequence_exact=score,
            corpus_identity=corpus.identity,official_result_sha256=file_hash(path),groups=groups,
            decoding='native greedy reference-token-length; same forward calls as official evaluation'))
    evaluate.score_predictions=observed
    evaluate.atomic_json=publish
    try:
        sys.argv=[sys.argv[0],*argv];evaluate.main()
    finally:evaluate.score_predictions=original;evaluate.atomic_json=original_write


if __name__=='__main__':main()
