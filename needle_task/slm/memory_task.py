"""Aligned retrospective-selection tasks with independent parsing and a causal certificate.

Payload hash buckets partition train/validation/test support; repetition across training
examples is allowed, but values and keys never repeat within an example.
"""
import hashlib
import random
import re
from .symbol_encoding import validate_mapping

LENGTHS=(2048,4096,8192)
VARIANTS=('delayed_cue','retirement')
KEYS=tuple(f'{i:03o}' for i in range(512))


def payload_allowed(value,seed):
    if seed not in (100,101,102):raise ValueError('Split seed must be 100, 101 or 102')
    bucket=int.from_bytes(hashlib.sha256(('ssa-rescore-payload-v1:'+value).encode()).digest()[:4],'big')%10
    return bucket<8 if seed==100 else bucket==seed-93


def generate_rows(count,seed,seen,variant,*,split_seed=None):
    if variant not in VARIANTS:raise ValueError('Unknown benchmark')
    split_seed=seed if split_seed is None else split_seed
    payload_allowed('a'*11,split_seed)
    rng=random.Random(seed)
    for i in range(count):
        length=LENGTHS[i%3];chunks=[];values={};used=set();keys=iter(rng.sample(KEYS,512))
        def write(marker):
            key=next(keys)
            while True:
                value=''.join(rng.choices('abcd',k=11))
                if value not in used and payload_allowed(value,split_seed):break
            used.add(value);values[key]=value;chunks.append(marker+key+value+'$')
            return key
        if variant=='delayed_cue':
            old=[write('=') for _ in range(28)];chosen=rng.sample(old,4)
            chunks.append('$'+''.join(chosen)+'=~~')
            new=[write('^') for _ in range(24)]
            chunks+=['~'*16]*((length-48)//16-54)
            query=rng.sample(chosen,2)+rng.sample(new,2)
        else:
            live=[write('=') for _ in range(30)];chunks+=['~'*16]*4
            for _ in range((length-48)//32-17):
                key=rng.choice(live);live.remove(key)
                chunks.append('^'+key+'$'+'~'*11);live.append(write('='))
            query=rng.sample(live,4)
        rng.shuffle(query);chunks.append('?'+''.join(query)+'=~~')
        prompt=''.join(chunks)+'~~~~';answer=''.join(values[k] for k in query)
        case_id=hashlib.sha256((variant+':'+prompt).encode()).hexdigest()
        if case_id in seen:raise ValueError('Duplicate complete example')
        seen.add(case_id)
        yield dict(task='selective_memory',benchmark=variant,prompt=prompt,completion=answer,
                   total_length=length,example_index=i,case_id=case_id,split_seed=split_seed)


def _event(chunk,variant):
    if chunk=='~'*16:return dict(kind='neutral')
    match=re.fullmatch(r'([=^])([0-7]{3})([abcd]{11})\$',chunk)
    if match:
        if variant=='retirement' and match[1]!='=':raise ValueError('Wrong write marker')
        return dict(kind='record',key=match[2],value=match[3],role='old' if match[1]=='=' else 'new')
    if re.fullmatch(r'[?$][0-7]{12}=~~',chunk):
        keys=[chunk[j:j+3] for j in range(1,13,3)]
        if len(set(keys))!=4:raise ValueError('Cue/query keys must be distinct')
        return dict(kind='query' if chunk[0]=='?' else 'cue',keys=keys)
    if variant=='retirement' and re.fullmatch(r'\^[0-7]{3}\$~{11}',chunk):
        return dict(kind='release',key=chunk[1:4])
    raise ValueError('Malformed aligned chunk')


def parse_prompt(prompt,variant):
    if variant not in VARIANTS or len(prompt)+44 not in LENGTHS or not prompt.endswith('~~~~'):
        raise ValueError('Unknown benchmark, length or final padding')
    chunks=[prompt[j:j+16] for j in range(0,len(prompt)-4,16)]
    events=[_event(c,variant) for c in chunks];n=len(events)
    if variant=='delayed_cue':
        expected=['record']*28+['cue']+['record']*24+['neutral']*(n-54)+['query']
    else:expected=['record']*30+['neutral']*4+['release','record']*((n-35)//2)+['query']
    if [e['kind'] for e in events]!=expected:raise ValueError('Wrong event schedule')
    records={};active=set();selected=set();evidence=[]
    for j,event in enumerate(events):
        kind=event['kind']
        if kind=='record':
            key=event['key']
            if key in records:raise ValueError('Record ID reused')
            if variant=='delayed_cue' and event['role']!=('old' if j<28 else 'new'):
                raise ValueError('Wrong delayed-cue record marker')
            records[key]=dict(event,source_start=16*j+4,source_end=16*j+15,chunk=j)
            active.add(key)
        elif kind=='cue':
            selected=set(event['keys'])
            if not selected<=active:raise ValueError('Cue names an unavailable record')
            active=selected.copy();evidence.append(dict(event,start=j*16,end=(j+1)*16))
        elif kind=='release':
            if event['key'] not in active:raise ValueError('Release names an inactive record')
            active.remove(event['key']);evidence.append(dict(event,start=j*16,end=(j+1)*16))
    query=events[-1]['keys']
    if not set(query)<=active:raise ValueError('Query names an inactive record')
    if variant=='delayed_cue' and sum(k in selected for k in query)!=2:
        raise ValueError('Expected two old and two new query records')
    output=[dict(key=k,role=records[k]['role'] if variant=='delayed_cue' else 'live',
                 source_start=records[k]['source_start'],source_end=records[k]['source_end'],
                 start=11*i,end=11*(i+1)) for i,k in enumerate(query)]
    return dict(completion=''.join(records[k]['value'] for k in query),output_records=output,
                records=records,evidence=evidence)


def causal_certificate(prompt,variant,prefix=False):
    """Simulate the frozen replay order: admit k-1 while current chunk k is visible.

    Decisions inspect only resident/candidate/window events; the active ledger is
    solely an assertion oracle and never supplies a retention priority.
    """
    if prefix:
        if len(prompt)%16:raise ValueError('Prefix must end on a chunk boundary')
        chunks=[prompt[j:j+16] for j in range(0,len(prompt),16)]
    else:
        answer=parse_prompt(prompt,variant)['completion'];text=prompt+answer
        chunks=[text[j:j+16] for j in range(0,len(text),16)]
    events=[];residents=[];active={};seen=set();decisions=[];max_required=0
    for k,chunk in enumerate(chunks):
        event=dict(kind='answer') if not prefix and k*16>=len(prompt)-4 else _event(chunk,variant)
        events.append(event);kind=event['kind']
        if kind=='record':
            if event['key'] in seen:raise ValueError('Record ID reused')
            seen.add(event['key']);active[event['key']]=k
        elif kind=='cue':
            if not set(event['keys'])<=active.keys():raise ValueError('Unavailable cue record')
            active={key:active[key] for key in event['keys']}
        elif kind=='release':
            if event['key'] not in active:raise ValueError('Inactive release')
            del active[event['key']]
        if k:
            slate=residents+[k-1];visible=slate+[k]
            cues=[events[j]['keys'] for j in visible if events[j]['kind']=='cue']
            released={events[j]['key'] for j in visible if events[j]['kind']=='release'}
            record_keys={events[j]['key'] for j in visible if events[j]['kind']=='record'}
            def priority(j):
                e=events[j]
                if e['kind']=='neutral':return 1
                if e['kind']=='release':return 2 if e['key'] in record_keys else 1
                if e['kind']=='record':
                    if e['key'] in released:return 0
                    if cues and e['role']=='old' and e['key'] not in cues[0]:return 0
                return 2
            if len(slate)>34:
                drop=min(slate,key=priority);slate.remove(drop)
                decisions.append(dict(step=k,evicted_chunk=drop,evicted_key=events[drop].get('key')))
            residents=slate
        if not set(active.values())<=set(residents+[k]):raise ValueError('Oracle lost a potentially queried source')
        max_required=max(max_required,len(active))
    return dict(feasible=True,mem_chunks=34,window_chunks=1,max_residents=len(residents),
                max_required_records=max_required,steps=len(chunks),decisions=decisions)


def encode_row(row,proof):
    mapping=validate_mapping(proof);variant=row['benchmark'];prompt=row['prompt']
    parsed=parse_prompt(prompt,variant)
    if row['task']!='selective_memory' or row['completion']!=parsed['completion'] or len(prompt)+44!=row['total_length']:
        raise ValueError('Task, target or length disagrees with independent parser')
    cert=causal_certificate(prompt,variant);cert.pop('decisions')
    ids=[mapping[c] for c in prompt+parsed['completion']]
    spans=[dict(start=r['source_start'],end=r['source_end'],unit='token') for r in parsed['output_records']]
    meta=dict(row,prompt_length=len(prompt),output_records=parsed['output_records'],source_spans=spans,
              evidence=parsed['evidence'],causal_certificate=cert,
              uniform_guess=dict(token_accuracy=.25,record_exact=4**-11,example_exact=4**-44))
    return dict(input_ids=ids,labels=[-100]*len(prompt)+ids[len(prompt):]),meta
