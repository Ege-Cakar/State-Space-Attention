"""Learned memory slots converted to window chunks (needle_task/slm/window_conversion.py) on the post-trained 400M SSA.

The model (M = 34 memory chunks, w = 1, C = 16: 576 readable tokens) reads every held-out window at conversion
counts k = 0 .. M: k memory slots become window chunks, so a query chunk reads the 1 + k most recent chunks plus the
M - k highest-scored older residents of its own unchanged scorer run. k = 0 is the native memory, k = M a sliding
window over the M + 1 most recent chunks without segment bias. Each k is read with keys at their original positions
('uncapped') and with every memory key at most CAP tokens before the query chunk ('capped',
needle_task/slm/position_cap.py; a cap of 2,032 cannot bind at 2K). 'learned' is the evaluator's own forward;
'uncapped' at k = 0 is its path control. Windows and targets are evaluate.heldout_nll's (consecutive context-token
windows, the last one partial).

    python experiments/diagnostics/window_conversion.py --checkpoint CK --corpus D/language-test \
        --contexts 2048 8192 --cap 2032 --output OUT

Writes OUT/<context>.npz (summed NLL per window position, saved after every window, so a rerun continues where the
last one stopped) and OUT/summary.json: per context, 'learned' and the lists 'uncapped' and 'capped' over k (window
w = k + 1), each with perplexity overall and per 512-token position bucket.
"""
import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path

LAYOUT = (34, 16, 1, 0, 0., True)   # memory chunks, chunk size, window chunks, eviction delay, score EMA, segment bias
BUCKET = 512


def conversion_nll(model, corpus, context, caps, path, device):
    """Summed NLL per target position: learned [context], converted [cap, k, context]; target counts [context];
    kept [k] = learned residents still read, summed over query chunks; steps = query chunks read."""
    import numpy as np
    import torch
    from torch.nn import functional as F
    from needle_task.slm.window_conversion import read_converted
    M = model.reader.cfg.mem_chunks
    autocast = lambda: (torch.autocast('cuda', dtype=torch.bfloat16) if model.evaluation_precision == 'bfloat16'
                        else nullcontext())
    s = dict(np.load(path)) if path.exists() else dict(
        learned=np.zeros(context), converted=np.zeros((len(caps), M + 1, context)), targets=np.zeros(context, dtype=np.int64),
        kept=np.zeros(M + 1, dtype=np.int64), steps=np.zeros((), dtype=np.int64), offset=np.zeros((), dtype=np.int64))
    model.eval()
    for offset in range(int(s['offset']), len(corpus.tokens), context):
        count = min(context, len(corpus.tokens) - offset)
        ids, labels, mask = (t.to(device) for t in corpus.batch(offset, 1, context, count))
        shifted = labels[0, 1:]; valid = shifted != -100

        def nll(logits):
            loss = F.cross_entropy(logits[0, :-1].float(), shifted.clamp(min=0), reduction='none')
            return torch.where(valid, loss, 0.).double().cpu().numpy()
        with torch.no_grad(), autocast():
            logits, mem, _, _, scores = model(ids, attention_mask=mask.bool(), phase=None, grad_checkpoint=False, return_aux=True)
            s['learned'][1:] += nll(logits); del logits
            scores = scores.permute(1, 0, 2)
            for k in range(M + 1):
                for c, cap in enumerate(caps):
                    logits, kept = read_converted(model, ids, mem, scores, k, cap)
                    s['converted'][c, k, 1:] += nll(logits)
                s['kept'][k] += kept.sum().item()
        s['targets'][1:] += valid.cpu().numpy(); s['steps'] += mem.residents.size(1); s['offset'] = np.array(offset + context)
        np.savez(str(path) + '.tmp.npz', **s); os.replace(str(path) + '.tmp.npz', path)
        print(context, 'window at token', offset, 'done', flush=True)
    return s


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True); p.add_argument('--corpus', required=True)
    p.add_argument('--contexts', type=int, nargs='+', required=True); p.add_argument('--cap', type=int, required=True)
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
    model, checkpoint = load_checkpoint_model(a.checkpoint, device=a.device, context_limit=max(a.contexts))
    cfg = model.reader.cfg
    if (cfg.mem_chunks, cfg.chunk_size, cfg.window_chunks, cfg.evict_delay, cfg.score_ema, cfg.seg_bias) != LAYOUT:
        raise ValueError('Unexpected SSA memory layout')
    caps = dict(uncapped=None, capped=a.cap)
    a.output.mkdir(parents=True, exist_ok=True)
    summary = dict(checkpoint_sha256=model.evaluation_checkpoint_sha256, step=int(checkpoint['step']),
                   gpu=torch.cuda.get_device_name() if a.device == 'cuda' else a.device,
                   precision=model.evaluation_precision, corpus_identity=corpus.identity, caps=caps, results={})
    for context in a.contexts:
        s = conversion_nll(model, corpus, context, list(caps.values()), a.output/f'{context}.npz', a.device)
        t = s['targets']; n = int(t.sum())
        row = lambda v: dict(nll=float(v.sum()), perplexity=math.exp(v.sum()/n), perplexity_by_position={
            f'{b}-{b+BUCKET}': math.exp(v[b:b+BUCKET].sum()/t[b:b+BUCKET].sum()) for b in range(0, context, BUCKET)})
        r = summary['results'][str(context)] = dict(targets=n, learned=row(s['learned']),
            mean_learned_residents_read=(s['kept']/s['steps']).tolist(),
            **{name: [row(s['converted'][c, k]) for k in range(cfg.mem_chunks + 1)] for c, name in enumerate(caps)})
        r['path_control_relative_nll_difference'] = abs(r['uncapped'][0]['nll'] - r['learned']['nll'])/r['learned']['nll']
        for name in caps:
            print(context, name, 'perplexity at k = 0 ..', cfg.mem_chunks, [round(x['perplexity'], 3) for x in r[name]], flush=True)
    atomic_json(a.output/'summary.json', summary)


if __name__ == '__main__':
    main()
