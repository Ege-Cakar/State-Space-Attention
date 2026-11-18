"""Fetch public task sources once, recording revisions, bytes and failed essay URLs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

from needle_task.slm.data import atomic_json, file_hash

HOTPot_REVISION='1908d6afbbead072334abe2965f91bd2709910ab'


def download(url, path):
    if path.exists(): return
    temporary=path.with_suffix(path.suffix+'.part')
    with urllib.request.urlopen(url,timeout=90) as response,temporary.open('wb') as f:
        while chunk:=response.read(1024*1024): f.write(chunk)
    temporary.replace(path)


def main():
    from datasets import load_dataset
    from bs4 import BeautifulSoup
    import html2text
    import nltk
    output,ruler=map(Path,sys.argv[1:]); output.mkdir(parents=True,exist_ok=True)
    for resource in ('punkt','punkt_tab'):
        if not nltk.download(resource,quiet=True): raise RuntimeError(f'Cannot obtain NLTK {resource}')
    receipt={'hotpotqa':{'dataset':'hotpotqa/hotpot_qa','config':'distractor','revision':HOTPot_REVISION}}
    for split,filename in [('train','train'),('dev','dev')]:
        url=f'https://rajpurkar.github.io/SQuAD-explorer/dataset/{filename}-v2.0.json'
        path=output/f'qa_1-{split}.json'; download(url,path)
        receipt[path.name]={'url':url,'sha256':file_hash(path),'bytes':path.stat().st_size}
    for split,hf_split in [('train','train'),('dev','validation')]:
        path=output/f'qa_2-{split}.json'
        if not path.exists():
            rows=load_dataset('hotpotqa/hotpot_qa','distractor',revision=HOTPot_REVISION,split=hf_split)
            with path.with_suffix('.part').open('w') as f:
                f.write('[')
                for i,row in enumerate(rows):
                    context=row['context']; value={'_id':row['id'],'question':row['question'],'answer':row['answer'],
                        'context':list(zip(context['title'],context['sentences']))}
                    if i: f.write(',\n')
                    json.dump(value,f,ensure_ascii=False)
                f.write(']\n')
            path.with_suffix('.part').replace(path)
        receipt[path.name]={'split':hf_split,'sha256':file_hash(path),'bytes':path.stat().st_size}
    source=ruler/'scripts/data/synthetic/json'
    urls=(source/'PaulGrahamEssays_URLs.txt').read_text().splitlines()
    cache=output/'essays'; cache.mkdir(exist_ok=True)
    def essay(item):
        index,url=item; actual=url.replace('http://','https://',1)
        path=cache/f'{index:04d}.txt'
        try:
            if not path.exists():
                with urllib.request.urlopen(actual,timeout=30) as response: raw=response.read()
                if '.html' in url:
                    converter=html2text.HTML2Text(); converter.ignore_images=True; converter.ignore_tables=True
                    converter.escape_all=True; converter.reference_links=False; converter.mark_code=False
                    text=converter.handle(str(BeautifulSoup(raw.decode('utf-8',errors='replace'),'html.parser').find('font')))
                else: text=raw.decode('utf-8')
                if len(text)<100: raise ValueError('Empty/short essay')
                path.write_text(text)
            return dict(url=url,fetched_url=actual,path=str(path),sha256=file_hash(path))
        except Exception as error: return dict(url=url,error=str(error))
    receipt['essays']=list(ThreadPoolExecutor(max_workers=8).map(essay,enumerate(urls)))
    good=[row for row in receipt['essays'] if 'path' in row]
    if not good: raise ValueError('No official essay background could be downloaded')
    # Like the official downloader: repository text first, then HTML, filename order.
    good.sort(key=lambda row:('.html' in row['url'],row['url'].split('/')[-1]))
    destination=source/'PaulGrahamEssays.json'
    destination.write_text(json.dumps({'text':''.join(Path(row['path']).read_text() for row in good)}))
    receipt['essay_artifact']={'path':str(destination),'sha256':file_hash(destination),'downloaded':len(good),'requested':len(urls)}
    receipt['generator_dependencies']={name:__import__('importlib.metadata',fromlist=['version']).version(name)
        for name in ('wonderwords','nltk','html2text','beautifulsoup4','transformers','datasets')}
    atomic_json(output/'assets_manifest.json',receipt)
    print(json.dumps({'assets_ready':str(output),'essays':len(good),'essay_failures':len(urls)-len(good)}))


if __name__=='__main__': main()
