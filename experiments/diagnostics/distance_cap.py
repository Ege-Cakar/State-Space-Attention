"""Query-key distance cap at evaluation (needle_task/slm/position_cap.py) on one post-trained 400M model.

Held-out language NLL at each context, summed per target position, read three ways: the evaluator's own forward
('native'), a cap that never binds ('unbound', the path control: it equals native up to kernel numerics) and the
cap ('capped': a key chunk more than CAP tokens before the query chunk is read as if it were CAP tokens before).

    python experiments/diagnostics/distance_cap.py --checkpoint CK --corpus D/language-test --contexts 2048 8192 \
        --unbound-cap 8192 --cap 2032 --output OUT

Writes OUT/<context>-<variant>.npz (nll and targets per window position; kept, so a rerun resumes) and
OUT/summary.json (perplexity overall and per 512-token position bucket).
"""
import argparse
import math
import os
from pathlib import Path

BUCKET = 512


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True); p.add_argument('--corpus', required=True)
    p.add_argument('--contexts', type=int, nargs='+', required=True)
    p.add_argument('--unbound-cap', type=int, required=True); p.add_argument('--cap', type=int, required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    import numpy as np
    import torch
    from needle_task.slm.data import TokenCorpus, atomic_json
    from needle_task.slm.evaluate import load_checkpoint_model
    from needle_task.slm.launch import configure_kernel_cache
    from needle_task.slm.position_cap import position_nll
    if a.device == 'cuda': configure_kernel_cache()
    corpus = TokenCorpus(a.corpus, verify=True)
    model, checkpoint = load_checkpoint_model(a.checkpoint, device=a.device, context_limit=max(a.contexts))
    variants = dict(native=None, unbound=a.unbound_cap, capped=a.cap)
    a.output.mkdir(parents=True, exist_ok=True)
    summary = dict(checkpoint_sha256=model.evaluation_checkpoint_sha256, step=int(checkpoint['step']),
                   corpus_identity=corpus.identity, gpu=torch.cuda.get_device_name() if a.device == 'cuda' else a.device,
                   variants=variants, results={})
    for context in a.contexts:
        for variant, cap in variants.items():
            path = a.output/f'{context}-{variant}.npz'
            if not path.exists():
                nll, targets = position_nll(model, corpus, context=context, device=a.device, cap=cap)
                np.savez(a.output/f'{context}-{variant}.tmp.npz', nll=nll.numpy(), targets=targets.numpy())
                os.replace(a.output/f'{context}-{variant}.tmp.npz', path)
            d = np.load(path); nll, targets = d['nll'], d['targets']
            summary['results'][f'{context}/{variant}'] = dict(
                nll=float(nll.sum()), targets=int(targets.sum()), perplexity=math.exp(nll.sum()/targets.sum()),
                perplexity_by_position={f'{s}-{s+BUCKET}': math.exp(nll[s:s+BUCKET].sum()/targets[s:s+BUCKET].sum())
                                        for s in range(0, context, BUCKET)})
            print(context, variant, summary['results'][f'{context}/{variant}']['perplexity'], flush=True)
    atomic_json(a.output/'summary.json', summary)


if __name__ == '__main__':
    main()
