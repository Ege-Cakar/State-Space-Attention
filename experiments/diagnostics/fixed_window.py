"""Scorer-bypassed memory layouts (needle_task/slm/fixed_window_probe.py) on the post-trained 400M SSA's reader.

A layout reads R chunks (--budget) per query chunk: its own, the w before it (--windows) and M = R - w - 1 older
chunks kept by a content-blind rule (--rule): uniform random eviction ('random', mostly recent chunks) or a
reservoir sample ('reservoir', a uniform sample of every chunk that has left the window). --sliding adds the sliding
window at the same R (M = R - 2, w = 1, drop the oldest), --full-attention a memory that never fills (every earlier
chunk is read). Every layout is read with keys at their original positions ('uncapped') and with every memory key
at most CAP tokens before the query chunk ('capped', needle_task/slm/position_cap.py). The window starting at token
o draws its memory with seed SEED + o. Windows and targets are evaluate.heldout_nll's (consecutive context-token
windows, the last one partial).

    python experiments/diagnostics/fixed_window.py --checkpoint CK --corpus D/language-test --context 8192 \
        --budget 36 --rule reservoir --windows 1 5 9 13 17 25 --cap 2032 --seed 0 --output OUT

Writes OUT/layouts.npz (summed NLL per window position, saved after every window, so a rerun continues where the
last one stopped) and OUT/summary.json: results['w<w>-<rule>' | 'sliding' | 'full-attention'] with the layout and,
for 'uncapped' and 'capped', perplexity overall and per 512-token position bucket.
"""
import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path

LAYOUT = (16, 0, 'original')   # chunk size, eviction delay, position mode of the 400M SSA
BUCKET = 512


def layouts(a, chunk):
    """[(label, M, w, rule)] in the order read."""
    rows = [(f'w{w}-{a.rule}', a.budget - w - 1, w, a.rule) for w in a.windows]
    if any(M < 1 for _, M, _, _ in rows): raise ValueError('every window must leave at least one memory chunk')
    if a.sliding: rows.append(('sliding', a.budget - 2, 1, 'recency'))
    if a.full_attention: rows.append(('full-attention', a.context//chunk - 2, 1, 'recency'))
    return rows


def layout_nll(model, corpus, context, rows, caps, seed, path, device):
    """Summed NLL per target position [layout, cap, context] and the target counts [context]."""
    import numpy as np
    import torch
    from torch.nn import functional as F
    from needle_task.slm.fixed_window_probe import read_layout
    autocast = lambda: (torch.autocast('cuda', dtype=torch.bfloat16) if model.evaluation_precision == 'bfloat16'
                        else nullcontext())
    s = dict(np.load(path)) if path.exists() else dict(nll=np.zeros((len(rows), len(caps), context)),
        targets=np.zeros(context, dtype=np.int64), offset=np.zeros((), dtype=np.int64))
    model.eval()
    for offset in range(int(s['offset']), len(corpus.tokens), context):
        count = min(context, len(corpus.tokens) - offset)
        ids, labels, mask = (t.to(device) for t in corpus.batch(offset, 1, context, count))
        shifted = labels[0, 1:]; valid = shifted != -100
        for i, (_, M, w, rule) in enumerate(rows):
            for c, cap in enumerate(caps):
                with torch.no_grad(), autocast(): logits = read_layout(model, ids, M, w, rule, seed=seed + offset, cap=cap)
                loss = F.cross_entropy(logits[0, :-1].float(), shifted.clamp(min=0), reduction='none')
                s['nll'][i, c, 1:] += torch.where(valid, loss, 0.).double().cpu().numpy()
        s['targets'][1:] += valid.cpu().numpy(); s['offset'] = np.array(offset + context)
        np.savez(str(path) + '.tmp.npz', **s); os.replace(str(path) + '.tmp.npz', path)
        print(context, 'window at token', offset, 'done', flush=True)
    return s


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True); p.add_argument('--corpus', required=True)
    p.add_argument('--context', type=int, required=True); p.add_argument('--budget', type=int, required=True)
    p.add_argument('--rule', choices=('random', 'reservoir'), required=True)
    p.add_argument('--windows', type=int, nargs='+', required=True)
    p.add_argument('--sliding', action='store_true'); p.add_argument('--full-attention', action='store_true')
    p.add_argument('--cap', type=int, required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--output', type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    import torch
    from needle_task.slm.data import TokenCorpus, atomic_json
    from needle_task.slm.evaluate import load_checkpoint_model
    from needle_task.slm.launch import configure_kernel_cache
    if a.device == 'cuda': configure_kernel_cache()
    corpus = TokenCorpus(a.corpus, verify=True)
    model, checkpoint = load_checkpoint_model(a.checkpoint, device=a.device, context_limit=a.context)
    cfg = model.reader.cfg
    if (cfg.chunk_size, cfg.evict_delay, cfg.position_mode) != LAYOUT: raise ValueError('Unexpected reader layout')
    rows, caps = layouts(a, cfg.chunk_size), dict(uncapped=None, capped=a.cap)
    a.output.mkdir(parents=True, exist_ok=True)
    s = layout_nll(model, corpus, a.context, rows, list(caps.values()), a.seed, a.output/'layouts.npz', a.device)
    t = s['targets']; n = int(t.sum())
    row = lambda v: dict(nll=float(v.sum()), perplexity=math.exp(v.sum()/n), perplexity_by_position={
        f'{b}-{b+BUCKET}': math.exp(v[b:b+BUCKET].sum()/t[b:b+BUCKET].sum()) for b in range(0, a.context, BUCKET)})
    results = {label: dict(memory_chunks=M, window_chunks=w, rule=rule, **{name: row(s['nll'][i, c]) for c, name in enumerate(caps)})
               for i, (label, M, w, rule) in enumerate(rows)}
    atomic_json(a.output/'summary.json', dict(
        checkpoint_sha256=model.evaluation_checkpoint_sha256, step=int(checkpoint['step']), context=a.context, budget=a.budget,
        targets=n, gpu=torch.cuda.get_device_name() if a.device == 'cuda' else a.device, precision=model.evaluation_precision,
        corpus_identity=corpus.identity, caps=caps, seed=a.seed, results=results))
    for label, r in results.items(): print(a.context, label, {name: round(r[name]['perplexity'], 3) for name in caps}, flush=True)


if __name__ == '__main__':
    main()
