"""Fresh training cases against caller-supplied, verified historical record streams.

No files are scanned or held-out records changed. Callers must supply every relevant
prior training/validation/test corpus and pin those corpus identities separately.
"""
from collections import Counter
import hashlib
import re
from . import cued_recall, higher_hop, memory_task

KINDS=('higher','cued','delayed_cue','retirement')


def case_hash(kind,row):
    return hashlib.sha256((kind+':'+row['prompt']).encode()).hexdigest()


def set_hash(values):
    digest=hashlib.sha256(b'fresh-atomic-exclusion-v1\0')
    for value in sorted(values):digest.update(value.encode()+b'\n')
    return digest.hexdigest()


def _source(value):
    if not isinstance(value,str) or not re.fullmatch('[abcd]{256}',value) or any(a==b for a,b in zip(value,value[1:])):
        raise ValueError('Expected a valid 256-symbol k-hop source')
    return value


def exclusion_units(kind,row):
    """Validate the target and return source strings, candidate payloads, or case IDs."""
    if kind not in KINDS:raise ValueError('Unknown atomic benchmark')
    prompt=row.get('prompt','');answer=row.get('completion')
    if not isinstance(prompt,str):raise ValueError('Prompt must be a string')
    if kind=='higher':
        match=re.fullmatch(r'\^(0|[1-9]|1[0-6])([abcd]{256})\?=',prompt)
        if row.get('task')!='khop' or not match:raise ValueError('Invalid higher-hop record')
        source=_source(match[2]);previous=[];last={}
        for i,c in enumerate(source):previous.append(last.get(c));last[c]=i
        indices=list(range(256));live=[True]*256
        for _ in range(int(match[1])):
            for i,j in enumerate(indices):
                if live[i]:
                    p=previous[j];live[i]=p is not None
                    if p is not None:indices[i]=p+1
        expected=''.join(source[j] if ok else '~' for j,ok in zip(indices,live))
        units={source}
    elif kind=='cued':
        if row.get('task')!='cued_recall':raise ValueError('Invalid cued record')
        expected,_=cued_recall.parse_prompt(prompt)
        units=set(re.findall(r'[4-7]=([abcd]{128})\$',prompt))
        if len(units)!=4:raise ValueError('Four distinct candidate payloads required')
    else:
        if row.get('task')!='selective_memory' or row.get('benchmark')!=kind:
            raise ValueError('Invalid selective-memory record')
        parsed=memory_task.parse_prompt(prompt,kind);expected=parsed['completion']
        digest=case_hash(kind,row)
        if row.get('case_id')!=digest:raise ValueError('Forged or missing case ID')
        values=[r['value'] for r in parsed['records'].values()]
        if len(set(values))!=len(values) or any(not memory_task.payload_allowed(v,row.get('split_seed')) for v in values):
            raise ValueError('Record values violate split support or within-example uniqueness')
        units={digest}
    if answer!=expected:raise ValueError('Stored target differs from the independent oracle')
    if kind!='higher' and (row.get('total_length')!=len(prompt)+len(expected) or row['total_length'] not in memory_task.LENGTHS):
        raise ValueError('Stored example length differs')
    return units


def collect_exclusions(kind,prior_records,*,extra_excluded=()):
    if kind not in KINDS:raise ValueError('Unknown atomic benchmark')
    extra=set(extra_excluded)
    if extra and kind!='higher':raise ValueError('Extra raw sources apply only to higher-hop')
    for source in extra:_source(source)
    units=set(extra);cases=set();count=0
    for row in prior_records:
        units.update(exclusion_units(kind,row));cases.add(case_hash(kind,row));count+=1
    audit=dict(prior_records=count,prior_unique_cases=len(cases),prior_units=len(units),
               prior_units_sha256=set_hash(units),prior_cases_sha256=set_hash(cases),
               extra_units=len(extra),extra_units_sha256=set_hash(extra))
    return units,cases,audit


def fresh_rows(kind,count,seed,prior_records,*,extra_excluded=()):
    """Return (iterator, audit); audit.complete becomes true only after exhaustion.

    Counts are explicit positive multiples of batch64; there is no model/budget
    default. Memory RNG seeds are independent of the unchanged training hash split.
    """
    if type(count) is not int or count<=0 or count%64 or type(seed) is not int:
        raise ValueError('Require a positive integer number of full batches and integer RNG seed')
    old_units,old_cases,audit=collect_exclusions(kind,prior_records,extra_excluded=extra_excluded)
    excluded=set(old_units)
    if kind=='higher':generated=higher_hop.generate_rows(count,seed,excluded)
    elif kind=='cued':generated=cued_recall.generate_rows(count,seed,excluded)
    else:generated=memory_task.generate_rows(count,seed,excluded,kind,split_seed=100)
    audit.update(version='fresh-atomic-v1',kind=kind,generation_seed=seed,
        payload_partition_seed=100 if kind in memory_task.VARIANTS else None,
        requested_examples=count,generated_examples=0,complete=False)
    def rows():
        new_units=set();new_cases=set();cells=Counter()
        for row in generated:
            units=exclusion_units(kind,row);case=case_hash(kind,row)
            if units&old_units or units&new_units or case in old_cases or case in new_cases:
                raise ValueError('A generated case repeats a historical or new exclusion unit')
            new_units.update(units);new_cases.add(case)
            cell=re.match(r'\^(\d+)',row['prompt'])[1] if kind=='higher' else str(row['total_length'])
            cells[cell]+=1;audit['generated_examples']+=1
            yield dict(row,generation_seed=seed)
        if audit['generated_examples']!=count:raise ValueError('Incomplete fresh training tranche')
        audit.update(complete=True,new_units=len(new_units),new_cases=len(new_cases),
            new_units_sha256=set_hash(new_units),new_cases_sha256=set_hash(new_cases),
            final_units_sha256=set_hash(old_units|new_units),cell_counts=dict(cells),
            old_new_unit_overlap=0,old_new_case_overlap=0)
    return rows(),audit
