"""Held-out language documents after the exact, frozen pretraining stream cursor."""
import argparse
import json
from pathlib import Path

from .data import atomic_json, file_hash, write_corpus
from .posttrain_data import digest


def language_holdout(output, spec, tokenizer, *, rows=None, minimum=1048576, blocked=None):
    if rows is None:
        from datasets import load_dataset
        rows=load_dataset(spec['dataset'],revision=spec['dataset_revision'],split=spec['split'],streaming=True)
        if spec['shuffle_buffer']: rows=rows.shuffle(seed=spec['seed'],buffer_size=spec['shuffle_buffer'])
    rows=iter(rows); blocked=set() if blocked is None else set(blocked)
    skipped=spec['source_documents_consumed']
    for index in range(skipped):
        try: row=next(rows)
        except StopIteration: raise ValueError('Source ended before pretraining cursor') from None
        blocked.add(digest(row[spec['text_field']]))
        if (index+1)%100000==0: print(json.dumps(dict(replayed_documents=index+1,of=skipped)),flush=True)
    stats=dict(minimum_input_tokens=minimum,duplicates_skipped=0,source_documents_skipped=skipped,
               last_document_complete=True,document_hashes=[])
    def documents():
        total=0
        for row in rows:
            text=row[spec['text_field']]; identity=digest(text)
            if identity in blocked:
                stats['duplicates_skipped']+=1; continue
            body=tokenizer.encode(text,add_special_tokens=False)
            if not body: continue
            ids=[tokenizer.bos_token_id,*body,tokenizer.eos_token_id]
            blocked.add(identity); stats['document_hashes'].append(identity)
            yield ids
            total+=len(ids)
            if total>=minimum:
                stats['actual_input_tokens']=total; return
        raise ValueError('Source ended before held-out language budget')
    provenance=dict(format='posttrain-language-holdout',split='test',source_stream=spec,
        tokenizer=dict(name=spec['tokenizer'],revision=spec['tokenizer_revision'],vocab_size=tokenizer.vocab_size),
        policy=dict(add_document_bos=True,add_document_eos=True,minimum_input_tokens=minimum,
                    source_cursor=skipped,whole_documents=True,normalized_document_dedup=True))
    write_corpus(output,documents(),vocab_size=tokenizer.vocab_size,provenance=provenance)
    atomic_json(Path(output)/'selection.json',stats)
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('pretrain-corpus','task-data','tokenizer-path','output'): p.add_argument('--'+name,required=True)
    a=p.parse_args()
    from transformers import AutoTokenizer
    source=Path(a.pretrain_corpus)/'manifest.json'; spec=json.loads(source.read_text())['provenance']
    blocked_path=Path(a.task_data)/'source_document_hashes.jsonl'
    blocked={json.loads(line) for line in blocked_path.read_text().splitlines()}
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer_path,local_files_only=True)
    result=language_holdout(a.output,spec,tokenizer,blocked=blocked)
    result.update(pretrain_manifest_sha256=file_hash(source),blocked_document_file_sha256=file_hash(blocked_path))
    atomic_json(Path(a.output)/'selection.json',result)


if __name__=='__main__': main()
