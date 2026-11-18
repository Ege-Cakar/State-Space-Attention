"""Cued random-payload recall plus four actively updated key values."""
import random
import re
from .symbol_encoding import validate_mapping

LENGTHS=(2048,4096,8192)


def generate_rows(count,seed,seen):
    rng=random.Random(seed)
    for i in range(count):
        length=LENGTHS[i%3];cue=rng.choice('4567');pieces=['^'+cue];payloads={}
        for key in rng.sample(list('4567'),4):
            while True:
                value=''.join(rng.choices('abcd',k=128))
                if value not in seen:break
            seen.add(value);payloads[key]=value;pieces.append(key+'='+value+'$')
        # Four candidate records (524), cue (2), query (7), answer (160).
        updates,remainder=divmod(length-693,11);latest={}
        initial=rng.sample(list('0123'),4)
        for j in range(updates):
            key=initial[j] if j<4 else rng.choice('0123')
            value=''.join(rng.choices('abcd',k=8));latest[key]=value
            pieces.append(key+'='+value+'$')
        pieces.extend(['~'*remainder,'?'+cue+'0123='])
        yield dict(task='cued_recall',prompt=''.join(pieces),completion=payloads[cue]+''.join(latest[k] for k in '0123'),
            total_length=length,payload_length=128,update_value_length=8,example_index=i)


def parse_prompt(prompt):
    match=re.fullmatch(r'\^(?P<cue>[4-7])(.+)\?(?P=cue)0123=',prompt)
    if not match:raise ValueError('Invalid cue/query framing')
    body=match[2].rstrip('~');records=list(re.finditer(r'([0-7])=([abcd]+)\$',body))
    if ''.join(m[0] for m in records)!=body or len(records)<8:
        raise ValueError('Invalid record stream')
    if {m[1] for m in records[:4]}!=set('4567') or any(m[1] not in '0123' for m in records[4:]):
        raise ValueError('Expected four candidate payloads followed by updates')
    values={};spans={}
    for j,m in enumerate(records):
        if len(m[2])!=(128 if j<4 else 8):raise ValueError('Wrong record value length')
        values[m[1]]=m[2];spans[m[1]]=dict(start=2+m.start(2),end=2+m.end(2),unit='token')
    keys=match[1]+'0123'
    if not all(k in values for k in keys):raise ValueError('A queried key was never initialized')
    return ''.join(values[k] for k in keys),[spans[k] for k in keys]


def answer_from_prompt(prompt):
    return parse_prompt(prompt)[0]


def encode_row(row,proof):
    mapping=validate_mapping(proof);prompt=row['prompt'];answer,spans=parse_prompt(prompt)
    if (row['task']!='cued_recall' or row['completion']!=answer or len(answer)!=160
            or len(prompt)+160!=row['total_length'] or row['total_length'] not in LENGTHS):
        raise ValueError('Cued target, length or task differs from the independent record oracle')
    ids=[mapping[c] for c in prompt+answer]
    return dict(input_ids=ids,labels=[-100]*len(prompt)+ids[len(prompt):]),dict(row,prompt_length=len(prompt),source_spans=spans)
