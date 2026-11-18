"""Fresh mixed-length k-hop training data (N 100/256/512/1,024, 6,240 each), new against prior k-hop cells.

Its single-token re-encoding is an exclusion input of the khop-n256, fresh and extra880 tranches.
"""
import hashlib
import random
import re

NAME='khop-w2048-cont-24960-s100-20261004-r1'
NS=[100,256,512,1024]

class Cases:
    def __init__(self):self.cases=set();self.prompts=set();self.pairs=set()
    def add(self,row,*,fresh=False):
        prompt=row.get('prompt',row.get('input'));case=(row['task'] if 'task' in row else 'khop',row['case_id'])
        pair=(prompt,row.get('completion'))
        if fresh and (case in self.cases or prompt in self.prompts or pair in self.pairs):
            raise ValueError('Duplicate prior/new case or prompt')
        self.cases.add(case)
        if prompt is not None:self.prompts.add(prompt);self.pairs.add(pair)


def check_generated(row,n):
    match=re.fullmatch(r'\^(\d+)([a-d]+)\?=',row['prompt'])
    if not match or len(match[2])!=n or not 0<=int(match[1])<=16:raise ValueError('Generated prompt differs')
    text=match[2];previous=[];last={}
    for i,c in enumerate(text):
        if i and c==text[i-1]:raise ValueError('Consecutive repeated generator symbol')
        previous.append(last[c]+1 if c in last else -1);last[c]=i
    indices=list(range(n))
    for _ in range(int(match[1])):indices=[previous[i] if i>=0 else -1 for i in indices]
    if row['completion']!=''.join(text[i] if i>=0 else '~' for i in indices):raise ValueError('Independent k-hop oracle differs')


def records(corpus):
    from needle_task.slm.mix import _records
    return _records(corpus)


def prepare_data(root,p):
    from transformers import AutoTokenizer
    from needle_task.config import DataConfig
    from needle_task.data import _generate_khop
    from needle_task.slm.data import ExampleCorpus,atomic_json,file_hash
    from needle_task.slm.posttrain_data import text_example,seed_for,write_jsonl
    from needle_task.slm.prepare import prepare_supervised_jsonl
    from needle_task.slm.mix import merge_examples
    target=root/'data'
    if target.exists():raise FileExistsError('Fresh data output required; preserve any failed preparation')
    target.mkdir(parents=True);seen=Cases();encoded=set();identities={};counts={}
    tokenizer_spec=p['tokenizer']
    tok=AutoTokenizer.from_pretrained(tokenizer_spec['name'],revision=tokenizer_spec['revision'],local_files_only=True)
    if tok.vocab_size!=tokenizer_spec['vocab_size']:raise ValueError('Tokenizer vocabulary differs')
    for spec in p['prior_corpora']:
        corpus=ExampleCorpus(spec['path'],verify=True)
        if corpus.identity!=spec['identity'] or corpus.manifest['provenance']['tokenizer']!=tokenizer_spec:raise ValueError('Prior corpus/tokenizer identity differs')
        identities[spec['path']]=corpus.identity
        for row,a,b in zip(records(corpus),corpus.offsets[:-1],corpus.offsets[1:]):
            seen.add(row)
            encoded.add(hashlib.sha256(corpus.tokens[int(a):int(b)].tobytes()).hexdigest())
            if row['task']=='khop':
                m=re.fullmatch(r'\^(\d+)([a-d]+)\?=',row['prompt'])
                if not m or not 0<=int(m[1])<=16 or len(m[2]) not in NS:raise ValueError('Prior k-hop grammar differs')
                key=(spec['role'],len(m[2]));counts[key]=counts.get(key,0)+1
    # Require complete earlier exposure plus every existing per-N validation/test cell.
    for role,count in [('pilot_train',6240),('refinement_train',24960),('validation',256),('test',500)]:
        if any(counts.get((role,n))!=count for n in NS):raise ValueError('Incomplete prior k-hop coverage: '+role)
    outputs=[]
    for n in NS:
        rng=random.Random(seed_for(NAME,1701,'khop',f'n{n}','generate'))
        cfg=DataConfig(context_length=n,payload_vocab_size=4,khop_k=(0,16));rows=[]
        for attempt in range(6240*10):
            row=text_example(_generate_khop(cfg,rng),'khop',len(rows))
            check_generated(row,n)
            try:seen.add(row,fresh=True)
            except ValueError:continue
            row['diagnostic_N']=n;rows.append(row)
            if len(rows)==6240:break
        if len(rows)!=6240:raise ValueError('Fresh generation exhausted')
        raw=target/'raw'/f'n{n}.jsonl';out=target/'prepared'/f'n{n}'/'train';write_jsonl(raw,rows)
        prepare_supervised_jsonl(raw,out,format='text',split='train',tokenizer_name=tokenizer_spec['name'],
            tokenizer_revision=tokenizer_spec['revision'],prompt_add_special_tokens=False,completion_add_special_tokens=False,tokenizer=tok)
        corpus=ExampleCorpus(out,verify=True)
        for a,b in zip(corpus.offsets[:-1],corpus.offsets[1:]):
            sha=hashlib.sha256(corpus.tokens[int(a):int(b)].tobytes()).hexdigest()
            if sha in encoded or int(b-a)>8192:raise ValueError('Encoded overlap or context overflow')
            encoded.add(sha)
        outputs.append(out)
    merge_examples([str(x) for x in outputs],target/'joint-s100',shuffle=True,seed=100)
    joint=ExampleCorpus(target/'joint-s100',verify=True)
    if len(records(joint))!=24960:raise ValueError('Wrong fresh exposure')
    atomic_json(target/'audit.json',dict(plan_sha256=file_hash(root/'plan.json'),prior_corpora=identities,
        prior_counts={f'{r}/{n}':v for (r,n),v in counts.items()},identity=joint.identity,examples=24960,
        case_prompt_target_and_token_overlap=False,N=NS,hops=[0,16]))
