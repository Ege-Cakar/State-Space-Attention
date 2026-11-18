"""Observe the native greedy answer; separately score payload and four updates."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
from needle_task.slm import evaluate
from needle_task.slm.data import ExampleCorpus,atomic_json,file_hash
from needle_task.slm.mix import _records


def summarize(rows,predictions,references):
    if not len(rows)==len(predictions)==len(references):raise ValueError('Incomplete generation')
    groups=defaultdict(lambda:dict(examples=0,whole_exact=0,payload_tokens=0,payload_correct_tokens=0,
        payload_exact=0,update_tokens=0,update_correct_tokens=0,updates_exact=0,update_keys=0,update_keys_exact=0))
    for row,pred,ref in zip(rows,predictions,references):
        if row['task']!='cued_recall' or len(pred)!=160 or len(ref)!=160:raise ValueError('Wrong answer contract')
        g=groups[str(row['total_length'])];g['examples']+=1;g['whole_exact']+=pred==ref
        for name,start,end in [('payload',0,128),('update',128,160)]:
            g[name+'_tokens']+=end-start;g[name+'_correct_tokens']+=sum(a==b for a,b in zip(pred[start:end],ref[start:end]))
        g['payload_exact']+=pred[:128]==ref[:128];g['updates_exact']+=pred[128:]==ref[128:]
        g['update_keys']+=4;g['update_keys_exact']+=sum(pred[j:j+8]==ref[j:j+8] for j in range(128,160,8))
    return dict(sorted(groups.items(),key=lambda x:int(x[0])))


def main():
    split=sys.argv.index('--');p=argparse.ArgumentParser();p.add_argument('--sidecar',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);a=p.parse_args(sys.argv[1:split]);argv=sys.argv[split+1:]
    corpus=ExampleCorpus(a.data,verify=True);rows=_records(corpus)
    refs=[corpus.labels[int(start)+row['prompt_length']:int(end)].tolist() for row,start,end in zip(rows,corpus.offsets[:-1],corpus.offsets[1:])]
    original=evaluate.score_predictions;write=evaluate.atomic_json;predictions=[]
    def observed(metric, guesses, references, **kwargs):
        if metric!='cued_recall_exact' or references!=refs:raise ValueError('Sidecar scoring contract differs')
        result=original(metric,guesses,references,**kwargs)
        predictions[:]=guesses
        return result
    def publish(path,result):
        groups=summarize(rows,predictions,refs)
        if sum(g['whole_exact'] for g in groups.values())/len(rows)!=result['score']:raise ValueError('Native exact score differs')
        write(path,result)
        atomic_json(a.sidecar,dict(primary_metric='generated_payload_token_accuracy',groups=groups,
            corpus_identity=corpus.identity,official_result_sha256=file_hash(path),
            decoding='native greedy reference-token-length; same forward calls as main evaluation'))
    evaluate.score_predictions=observed;evaluate.atomic_json=publish
    try:sys.argv=[sys.argv[0],*argv];evaluate.main()
    finally:evaluate.score_predictions=original;evaluate.atomic_json=write

if __name__=='__main__':main()
