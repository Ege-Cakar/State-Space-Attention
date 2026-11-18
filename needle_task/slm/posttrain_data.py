"""Versioned post-training source adapters; no implicit truncation or split reuse."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import runpy
import subprocess
import sys
import unicodedata

from ..config import DataConfig
from ..data import _generate_khop, _generate_lm_vt
from ..mqar import generate_mqar
from .data import ExampleCorpus, atomic_json, file_hash
from .mix import merge_examples
from .prepare import _jsonl, _text_row, _write_supervised, prepare_ruler_jsonl, prepare_supervised_jsonl


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC',text).lower().split())


def digest(text):
    return hashlib.sha256(normalized(text).encode()).hexdigest()


def seed_for(recipe, base, task, cell, purpose):
    return int(hashlib.sha256(f'{recipe}|{base}|{task}|{cell}|{purpose}'.encode()).hexdigest()[:8],16)


def qa_pools(train, dev, *, seed, validation=256, test=500):
    seen=set()
    def unique(rows):
        result=[]
        for row in sorted(rows,key=lambda r:hashlib.sha256(f'{seed}|{r["id"]}'.encode()).hexdigest()):
            key=normalized(row['query'])
            if key not in seen:
                seen.add(key); result.append(row)
        return result
    train=unique(train); held=unique(dev)
    if len(held)<validation+test:
        raise ValueError('Insufficient independent QA questions')
    return {'train':train,'validation':held[:validation],'test':held[validation:validation+test]}


def qa_prompt(row, documents, tokenizer, *, cap, reserve, template, seed):
    """Official document framing, preserving every source context before distractors."""
    rng=random.Random(seed); required=list(dict.fromkeys(row['context']))
    def render(docs):
        ordered=list(docs); random.Random(seed).shuffle(ordered)
        context='\n\n'.join(f'Document {i+1}:\n{doc}' for i,doc in enumerate(ordered))
        return template.format(context=context,query=row['query'])
    def fits(text): return len(tokenizer.encode(text,add_special_tokens=False))+reserve<=cap
    if not fits(render(required)):
        raise ValueError('Required gold documents exceed context cap')
    extras=list(dict.fromkeys(row.get('more_context',[])))
    rng.shuffle(extras)
    # Bounded draws avoid an O(total source documents) shuffle per question.
    extras.extend(documents[i] for i in rng.sample(range(len(documents)),min(128,len(documents))))
    used=set(required); answer=render(required)
    for doc in extras:
        if doc in used: continue
        candidate=render(required+[doc])
        if not fits(candidate): break
        required.append(doc); used.add(doc); answer=candidate
    return answer


def read_qa(path, task):
    data=json.loads(Path(path).read_text()); rows=[]
    if task=='qa_1':
        for article in data['data']:
            more=[p['context'] for p in article['paragraphs']]
            for p in article['paragraphs']:
                for q in p['qas']:
                    answers=[a['text'] for a in q['answers'] if a['text'].strip()]
                    if not q.get('is_impossible',False) and answers:
                        rows.append(dict(id=q['id'],query=q['question'],outputs=answers,
                                         context=[p['context']],more_context=more))
    else:
        for q in data:
            rows.append(dict(id=q['_id'],query=q['question'],outputs=[q['answer']],
                context=[title+'\n'+''.join(lines) for title,lines in q['context']]))
    return rows,sorted({doc for row in rows for doc in row['context']})


def text_example(example, task, case_id):
    prompt=example.sequence[:example.answer_start]
    row=dict(task=task,prompt=prompt,completion=example.answer,id=case_id,
             case_id=digest(json.dumps([sorted(re.findall(r'VAR [a-z]+ = (?:VAR [a-z]+|[0-9]+) \.',example.context)),example.query]) if task=='mkvt' else prompt),source_spans=[dict(start=example.source_offset+pos,
                 end=example.source_offset+pos+len(needle),unit='char')
                 for pos,needle in zip(example.positions,example.needles)])
    return row


def query_token_start(prompt, tokenizer):
    start=prompt.rindex('?')
    offsets=tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
    return next(i for i,(_,end) in enumerate(offsets) if end>start)


def mkvt_rows(tokenizer, documents, *, count, cap, K, B, seed):
    rng=random.Random(seed); length=round(cap*3.6); accepted=0
    for attempt in range(count*1000):
        pieces=[]; ids=[]; size=0
        for index in rng.sample(range(len(documents)),min(256,len(documents))):
            pieces.append(documents[index]); ids.append(digest(documents[index])); size+=len(documents[index])+2
            if size>=cap*10: break
        filler='\n\n'.join(pieces)
        cfg=DataConfig(context_length=length,num_pairs=B,num_triggered=K,key_length=3,value_length=2,
                       chain_length=1,trigger_token='a',query_predictability=1.,alias_query='name')
        try: example=_generate_lm_vt(cfg,rng,documents=[filler])
        except RuntimeError: continue
        row=text_example(example,'mkvt',accepted)
        encoded,metadata=_text_row(row,tokenizer,False,False)
        total=metadata['prompt_length']+8
        if not .9*cap<=total<=cap:
            length=max(512,round(length*(.96*cap/total))); continue
        query_start=query_token_start(row['prompt'],tokenizer)
        if any(s['end']>query_start-33 for s in metadata['source_spans']): continue
        row['query_token_start']=query_start
        if len(encoded['input_ids'])>cap: raise ValueError('MKVT answer exceeds reserved space')
        row['source_documents']=ids; row['load']=dict(K=K,B=B,cap=cap)
        yield row; accepted+=1
        if accepted==count: return
    raise ValueError('MKVT exceeded bounded generation attempts')


def ruler_case(row, task):
    text=row['input']
    if task.startswith('niah_'):
        structured=sorted(re.findall(r'One of the special magic [a-z]+ for (.*?) is: (.*?)\.',text))
        questions=re.findall(r'What (?:is|are all) the special magic [^\n]+',text)
        if not questions: raise ValueError('Missing official NIAH query')
        query=questions[-1]
    elif task=='vt':
        structured=re.findall(r'VAR [A-Z]+ = (?:VAR [A-Z]+|[0-9]+)',text)
        query=text[text.rindex('Question:'):]
    else:
        structured=sorted(Counter(re.findall(r'[A-Za-z]+',text)).items()); query=''
    if not structured: raise ValueError(f'Cannot extract structured source case: {task}')
    return digest(json.dumps([structured,query],sort_keys=True))


def cells(recipe):
    data=recipe['data']; result=[]
    for K,B in data['mkvt']['loads_K_B']:
        for cap,n in zip(data['mkvt']['total_token_caps'],data['mkvt']['examples_per_load_and_cap']):
            result.append(dict(task='mkvt',name=f'k{K}-b{B}-c{cap}',count=n,cap=cap,K=K,B=B))
    for length,pairs in data['mqar']['length_pairs']:
        result.append(dict(task='mqar',name=f'l{length}-p{pairs}',count=data['mqar']['examples_per_cell'],cap=8192,length=length,pairs=pairs))
    for n in data['khop']['N_symbols']:
        result.append(dict(task='khop',name=f'n{n}',count=data['khop']['examples_per_N'],cap=8192,N=n))
    for task in data['ruler']['tasks']:
        for cap,n in zip(data['ruler']['total_token_caps'],data['ruler']['examples_per_task_and_cap']):
            result.append(dict(task=task,name=f'c{cap}',count=n,cap=cap))
    return result


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')


def prepare_all(recipe_path, output, ruler, assets, stories, tokenizer_path):
    from transformers import AutoTokenizer
    import yaml
    recipe=json.loads(Path(recipe_path).read_text()); root=Path(output); root.mkdir(parents=True,exist_ok=True)
    assets=Path(assets); ruler=Path(ruler)
    revision=subprocess.check_output(['git','-C',str(ruler),'rev-parse','HEAD'],text=True).strip()
    if revision!=recipe['data']['ruler']['source_commit'] or subprocess.check_output(
            ['git','-C',str(ruler),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise ValueError('RULER source must be the unchanged pinned checkout')
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    identity={k:recipe['tokenization'][k] for k in ('name','revision','vocab_size')}
    if tokenizer.vocab_size!=identity['vocab_size']: raise ValueError('Tokenizer vocabulary mismatch')
    constants=runpy.run_path(str(ruler/'scripts/data/synthetic/constants.py'))['TASKS']
    settings=yaml.safe_load((ruler/'scripts/synthetic.yaml').read_text())
    common=dict(tokenizer_name=identity['name'],tokenizer_revision=identity['revision'],
                prompt_add_special_tokens=False,completion_add_special_tokens=False,tokenizer=tokenizer)
    docs={'train':[],'validation':[],'test':[]}; seen_docs=set()
    for doc in Path(stories).read_text().split('<|endoftext|>'):
        if not doc.strip() or 'VAR ' in doc: continue
        identity_hash=digest(doc)
        if identity_hash in seen_docs: continue
        seen_docs.add(identity_hash)
        bucket=int(identity_hash,16)%100
        docs['train' if bucket<80 else 'validation' if bucket<90 else 'test'].append(doc.strip())
    qa={}; qa_documents={}; rejected={}
    template=constants['qa']['template']+constants['qa']['answer_prefix']
    for task in ('qa_1','qa_2'):
        raw={}; qa_documents[task]={}
        for split in ('train','dev'):
            rows,documents=read_qa(assets/f'{task}-{split}.json',task); eligible=[]
            for row in rows:
                try:
                    if len(tokenizer.encode(row['outputs'][0],add_special_tokens=False))>32: continue
                    qa_prompt(row,[],tokenizer,cap=4096,reserve=32,template=template,seed=0)
                except ValueError: continue
                eligible.append(row)
            raw[split]=eligible; qa_documents[task][split]=documents
            rejected[f'{task}/{split}']=len(rows)-len(eligible)
        qa[task]=qa_pools(raw['train'],raw['dev'],seed=seed_for(recipe['id'],2701,task,'questions','split'))
    with (root/'source_document_hashes.jsonl').open('x') as hashes:
        essay_documents=[p.read_text() for p in sorted((assets/'essays').glob('*.txt'))]
        essay_documents.append(json.loads((ruler/'scripts/data/synthetic/json/PaulGrahamEssays.json').read_text())['text'])
        for pool in [*docs.values(),essay_documents,*(pool for task in qa_documents.values() for pool in task.values())]:
            for document in pool: hashes.write(json.dumps(digest(document))+'\n')
    sources=[]; evaluations=[]; all_cases={}; qa_source_used={}; prepared=[]
    for cell in cells(recipe):
        task=cell['task']; name=f'{task}-{cell["name"]}'
        for split,base in [('train',1701),('validation',2701),('test',3701)]:
            count=cell['count'] if split=='train' else 256 if split=='validation' else 1000 if task=='mqar' else 500
            seed=seed_for(recipe['id'],base,task,cell['name'],'generate')
            raw=root/'raw'/name/f'{split}.jsonl'; out=root/'prepared'/name/split
            if out.exists(): raise FileExistsError(f'Fresh preparation required: {out}')
            if task=='mkvt':
                rows=mkvt_rows(tokenizer,docs[split],count=count,cap=cell['cap'],K=cell['K'],B=cell['B'],seed=seed)
            elif task=='khop':
                rng=random.Random(seed); cfg=DataConfig(context_length=cell['N'],payload_vocab_size=4,khop_k=(0,16))
                rows=(text_example(_generate_khop(cfg,rng),task,i) for i in range(count))
            elif task=='mqar':
                ids,labels,mask,queries=generate_mqar(8192,count,cell['length'],cell['pairs'],seed)
                rows=(dict(task=task,id=i,case_id=hashlib.sha256(ids[i].numpy().tobytes()).hexdigest(),
                    input_ids=ids[i].tolist(),labels=labels[i].masked_fill(~mask[i],-100).tolist(),
                    query_indices=(queries[i]+1).tolist()) for i in range(count))
            elif task.startswith('qa_'):
                start=(0 if cell['cap']==4096 else count) if split=='train' else 0
                chosen=qa[task][split][start:start+count]
                if len(chosen)!=count: raise ValueError('Insufficient QA training questions')
                documents=qa_documents[task]['train' if split=='train' else 'dev']
                rows=(dict(id=q['id'],task=task,case_id=digest(q['query']),outputs=q['outputs'],
                    source_documents=[digest(doc) for doc in q['context']],
                    input=qa_prompt(q,documents,tokenizer,cap=cell['cap'],reserve=32,template=template,seed=seed+i))
                    for i,q in enumerate(chosen))
            else:
                config=settings[task]; base_config=constants[config['task']]
                raw.parent.mkdir(parents=True,exist_ok=True)
                command=[sys.executable,str(ruler/f'scripts/data/synthetic/{config["task"]}.py'),
                    '--save_dir',str(raw.parent.parent),'--save_name',name,'--subset',split,
                    '--tokenizer_path',str(tokenizer_path),'--tokenizer_type','hf','--max_seq_length',str(cell['cap']),
                    '--tokens_to_generate',str(base_config['tokens_to_generate']),'--num_samples',str(count),
                    '--random_seed',str(seed),'--template',base_config['template']+base_config.get('answer_prefix','')]
                for k,v in config['args'].items(): command += ['--'+k,str(v)]
                with (raw.parent/f'{split}.generation.log').open('w') as log:
                    subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
                generated=list(_jsonl(raw))
                for row in generated: row['case_id']=ruler_case(row,task)
                raw.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in generated))
                rows=None
            if rows is not None: write_jsonl(raw,rows)
            if task in ('mkvt','khop','mqar'):
                if task=='mqar':
                    prepare_supervised_jsonl(raw,out,format='tokens',split=split,vocab_size=32000,
                        tokenizer_name='atomic-mqar-8192',tokenizer_revision=recipe['data']['mqar']['upstream_commit'])
                else: prepare_supervised_jsonl(raw,out,format='text',split=split,**common)
            else:
                prepare_ruler_jsonl(raw,out,task=task,split=split,completion_format='first' if task.startswith('qa_') else 'delimiter',
                    completion_delimiter=', ',answer_prefix_policy='append',**common)
            corpus=ExampleCorpus(out,verify=True)
            records=list(_jsonl(out/'records.jsonl'))
            if len(records)!=count: raise ValueError('Wrong cell count')
            max_new=8 if task=='mkvt' else 4096 if task=='khop' else 1 if task=='mqar' else recipe['evaluation']['ruler']['max_new_tokens'][task]
            for row,a,b in zip(records,corpus.offsets[:-1],corpus.offsets[1:]):
                length=int(b-a)
                if length>cell['cap'] or (task not in ('mkvt','khop','mqar') and row['prompt_length']+max_new>cell['cap']):
                    raise ValueError(f'Context overflow in {name}/{split}')
                key=(task,row.get('case_id',digest(row.get('input',row.get('prompt','')))))
                if key in all_cases and all_cases[key]!=split: raise ValueError(f'Source-case overlap: {name}')
                all_cases[key]=split
                encoded=hashlib.sha256(corpus.tokens[int(a):int(b)].tobytes()).hexdigest()
                if encoded in all_cases: raise ValueError(f'Duplicate encoded example: {name}')
                all_cases[encoded]=split
                if task.startswith('qa_'):
                    qa_source_used.setdefault(split,set()).update(row['source_documents'])
            if task=='mqar' and split!='train':
                wrapped=root/'bridged'/name/split
                merge_examples([out],wrapped,shuffle=False,seed=seed,embedding_tokenizer=identity,
                               native_id_sources={str(out.resolve()):corpus.identity}); out=wrapped
            prepared.append(dict(cell=cell,split=split,path=str(out.resolve()),examples=count))
            if split=='train': sources.append(out)
            else:
                metric=recipe['evaluation'][task]['metric'] if task in ('mkvt','mqar','khop') else recipe['evaluation']['ruler']['metrics'][task]
                evaluations.append(dict(kind='task',protocol=dict(task=task,load=cell['name'],split=split),data=str(out.resolve()),
                    metric=metric,max_new_tokens=max_new,context_limit=cell['cap'],skip_special_tokens=task not in ('mkvt','mqar','khop'),
                    generation_length='reference_length' if task in ('mkvt','khop') else 'fixed'))
            print(json.dumps(dict(prepared=name,split=split,examples=count)),flush=True)
    native={str(p.resolve()):ExampleCorpus(p).identity for p in sources if p.parent.name.startswith('mqar-')}
    mixed=root/'joint-s100'
    merge_examples(sources,mixed,shuffle=True,seed=100,phase_fraction=.4,
                   embedding_tokenizer=identity,native_id_sources=native)
    manifest=dict(recipe_sha256=file_hash(recipe_path),tokenizer=identity,train=str(mixed.resolve()),
        evaluations=evaluations,cells=prepared,qa_rejected=rejected,
        qa_shared_gold_documents={split:len(qa_source_used.get('train',set())&qa_source_used.get(split,set())) for split in ('validation','test')},
        source_hashes={str(p):file_hash(p) for p in [Path(stories),*sorted(assets.glob('*.json'))]})
    atomic_json(root/'data_manifest.json',manifest)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('recipe','output','ruler','assets','stories','tokenizer-path'): p.add_argument('--'+name,required=True)
    a=p.parse_args()
    prepare_all(a.recipe,a.output,a.ruler,a.assets,a.stories,a.tokenizer_path)


if __name__=='__main__': main()
