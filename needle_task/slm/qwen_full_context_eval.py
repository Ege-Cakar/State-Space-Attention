"""Qwen3-1.7B-Base with full attention and no training on the 400M RULER test sets (the full-attention column of
Qwen3-1.7B-Base in the scorer-transfer table).

The unmodified Hugging Face model, in bfloat16, reads every prompt whole. Each test set is a 400M RULER set, tokenized
for the 400M models: the prepared prompt is decoded with the corpus tokenizer (special tokens skipped) and encoded
with Qwen's tokenizer (no special tokens); transformers' greedy generation of the task's max_new_tokens in Qwen
tokens, stopping early at end-of-text; the new tokens decoded with special tokens skipped; official string match.
Context lengths are in the original tokenizer's tokens; Qwen's prompt lengths are recorded per row. Rows are
journaled, so an interrupted task continues. Weights and tokenizer come from the cache named by QWEN_CACHE_DIR
(default: the Hugging Face cache).
"""
import json
import os
from pathlib import Path

MODEL, REVISION = 'Qwen/Qwen3-1.7B-Base', 'ea980cb0a6c2ae4b936e82123acc929f1cec04c1'


def label(spec):
    return '-'.join(Path(spec['data']).parts[-2:])          # e.g. cwe-c4096-test


def evaluate_set(model, qwen, spec, out):
    """One RULER test set (an evaluation spec): writes `out`/<label>.json, rows journaled in `out`/<label>.jsonl."""
    import torch
    from .data import ExampleCorpus, atomic_json
    from .evaluate import _load_tokenizer, _records, score_predictions
    corpus = ExampleCorpus(spec['data'], verify=True)
    journal = out/f'{label(spec)}.jsonl'
    if (out/f'{label(spec)}.json').exists(): return
    records, source = _records(corpus), _load_tokenizer(corpus.manifest)
    done = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    encode = lambda text: qwen(text, add_special_tokens=False, return_tensors='pt').input_ids.cuda()

    def generate(prompt, count):
        with torch.no_grad():
            ids = model.generate(prompt, max_new_tokens=count, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=qwen.eos_token_id)
        return qwen.decode(ids[0, prompt.size(1):], skip_special_tokens=True)
    with journal.open('a') as log:
        for number in range(len(done), len(records)):
            row = records[number]; a, b = int(corpus.offsets[number]), int(corpus.offsets[number + 1])
            raw = corpus.tokens[a:b].astype('int64').tolist()
            prompt = encode(source.decode(raw[:row['prompt_length']], skip_special_tokens=True))
            r = dict(prediction=generate(prompt, spec['max_new_tokens']), reference=row['outputs'])
            r.update(index=number, qwen_prompt_tokens=prompt.size(1)); done.append(r)
            log.write(json.dumps(r) + '\n'); log.flush()
    n = len(done); result = dict(data=spec['data'], family='ruler', metric=spec['metric'], context_limit=spec['context_limit'],
                                 examples=n, mean_qwen_prompt_tokens=sum(r['qwen_prompt_tokens'] for r in done)/n)
    result['score_percent'] = score_predictions(spec['metric'], [r['prediction'] for r in done], [r['reference'] for r in done])
    atomic_json(out/f'{label(spec)}.json', result); print(json.dumps(result), flush=True)


def score(spec, out):
    """Load the model and score one test set into directory `out`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cache = os.environ.get('QWEN_CACHE_DIR')
    qwen = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=cache)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, cache_dir=cache, torch_dtype=torch.bfloat16).cuda().eval()
    Path(out).mkdir(parents=True, exist_ok=True)
    evaluate_set(model, qwen, spec, Path(out))
