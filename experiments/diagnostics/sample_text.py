"""Continue held-out SlimPajama test documents with each 400M checkpoint, to read whether a model still writes fluent
English. Greedy decoding is the evaluator's full-prefix recomputation; nucleus sampling runs the same loop with a
seeded top-p sampler.

    python experiments/diagnostics/sample_text.py --LABEL CK [--LABEL CK ...] --corpus D/language-test \
        --documents 16 --prompt-tokens 128 --new-tokens 128 --top-p 0.9 --temperature 1 --seed 0 --output OUT

Every other `--LABEL CK` pair names a checkpoint. Writes OUT/<LABEL>.json per checkpoint (kept, so a rerun resumes)
and OUT/samples.md, which lists every model's continuations under each prompt, in the order given.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from needle_task.slm.data import TokenCorpus, atomic_json
from needle_task.slm.evaluate import _forward, _load_tokenizer, checkpoint_report, greedy_generate, load_checkpoint_model


def documents(corpus, count, length):
    """The first `count` documents in corpus order with at least `length` tokens, cut to `length`."""
    starts = [int(a) for a, b in zip(corpus.offsets[:-1], corpus.offsets[1:]) if b - a >= length][:count]
    if len(starts) < count:
        raise ValueError(f'Only {len(starts)} documents have {length} tokens')
    return torch.from_numpy(np.stack([corpus.tokens[s:s+length] for s in starts]).astype(np.int64))


def nucleus_generate(model, prompts, *, max_new_tokens, top_p, temperature, seed):
    """Full-prefix recomputation; each token is drawn from the smallest top set with mass >= top_p."""
    generator = torch.Generator(prompts.device).manual_seed(seed)
    ids = prompts
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = _forward(model, ids, torch.ones_like(ids, dtype=torch.bool))[:, -1].float()
            probs, order = torch.softmax(logits/temperature, -1).sort(-1, descending=True)
            probs[probs.cumsum(-1) - probs >= top_p] = 0  # drop tokens once the mass before them reaches top_p
            ids = torch.cat((ids, order.gather(-1, torch.multinomial(probs, 1, generator=generator))), 1)
    return ids


def checkpoints(rest):
    """[(label, path)] from the remaining arguments, pairs of --LABEL PATH."""
    if len(rest) % 2 or not rest or not all(r.startswith('--') for r in rest[::2]):
        raise SystemExit(f'Checkpoints must be given as --LABEL PATH pairs, got {rest}')
    return [(flag[2:], path) for flag, path in zip(rest[::2], rest[1::2])]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)  # a label never matches an option by prefix
    parser.add_argument('--corpus', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--documents', type=int, required=True); parser.add_argument('--prompt-tokens', type=int, required=True)
    parser.add_argument('--new-tokens', type=int, required=True); parser.add_argument('--top-p', type=float, required=True)
    parser.add_argument('--temperature', type=float, required=True); parser.add_argument('--seed', type=int, required=True)
    a, rest = parser.parse_known_args(argv)
    entries = checkpoints(rest)
    corpus = TokenCorpus(a.corpus, verify=True)
    tokenizer = _load_tokenizer(corpus.manifest)
    n = a.prompt_tokens
    docs = documents(corpus, a.documents, n + a.new_tokens)
    text = lambda ids: [tokenizer.decode(row) for row in ids.tolist()]
    protocol = dict(corpus_identity=corpus.identity, documents=a.documents, prompt_tokens=n, new_tokens=a.new_tokens,
                    top_p=a.top_p, temperature=a.temperature, seed=a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    for label, path in entries:
        out = a.output/f'{label}.json'
        if out.exists():
            continue
        model, checkpoint = load_checkpoint_model(path, device=a.device)
        prompts = docs[:, :n].to(a.device)
        greedy = greedy_generate(model, prompts, max_new_tokens=a.new_tokens, context_limit=n + a.new_tokens,
                                 device=a.device)['sequences']
        nucleus = nucleus_generate(model, prompts, max_new_tokens=a.new_tokens, top_p=a.top_p,
                                   temperature=a.temperature, seed=a.seed)
        samples = [dict(prompt=p, reference=r, greedy=g, nucleus=s) for p, r, g, s in
                   zip(text(docs[:, :n]), text(docs[:, n:]), text(greedy[:, n:]), text(nucleus[:, n:]))]
        atomic_json(out, dict(label=label, checkpoint=checkpoint_report(path, checkpoint, model), protocol=protocol,
                              samples=samples))
        print(f'{label}: done', flush=True)
        del model, checkpoint
        if a.device == 'cuda': torch.cuda.empty_cache()
    results = [json.loads((a.output/f'{label}.json').read_text()) for label, _ in entries]
    quote = lambda s: '\n'.join('> ' + line for line in s.split('\n'))
    lines = [f'# Continuations of held-out SlimPajama test documents\n\n`{json.dumps(protocol)}`\n']
    for i, sample in enumerate(results[0]['samples']):
        lines += [f'## Document {i}\n', '**Prompt**\n', quote(sample['prompt']), '\n**True continuation**\n',
                  quote(sample['reference'])]
        for r in results:
            lines += [f"\n### {r['label']}\n", '*Greedy*\n', quote(r['samples'][i]['greedy']),
                      f"\n*Nucleus (top-p {a.top_p}, T {a.temperature})*\n", quote(r['samples'][i]['nucleus'])]
        lines.append('')
    (a.output/'samples.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
