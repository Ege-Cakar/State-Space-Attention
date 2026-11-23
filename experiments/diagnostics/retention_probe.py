"""Which chunks a 400M SSA keeps during language modeling (needle_task/slm/retention_probe.py).

The held-out language corpus is cut into consecutive full CONTEXT-token windows (the last, partial window is
skipped); each window gets one forward in evaluation mode (phase None, bf16 autocast for bf16 checkpoints, as the
evaluator), and the scorer's memberships and decisions are read from it. Measures: overlap with a sliding window over
the most recent chunks, resident ages, survival times, and the share of decisions that drop the oldest chunk or the
incoming candidate.

    python experiments/diagnostics/retention_probe.py --checkpoint CK --corpus D/language-test --context 8192 --output OUT

Writes OUT/summary.json (pooled statistics) and OUT/overlap-by-step.npz (overlap per window and step, survival per
chunk; the per-window overlap range is overlap.mean(1)).
"""
import argparse
from contextlib import nullcontext
from pathlib import Path

LAYOUT = (34, 16, 0)   # memory chunks, chunk size, eviction delay of the 400M SSA


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True); p.add_argument('--corpus', required=True)
    p.add_argument('--context', type=int, required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    import numpy as np
    import torch
    from needle_task.slm import retention_probe
    from needle_task.slm.data import TokenCorpus, atomic_json
    from needle_task.slm.evaluate import load_checkpoint_model
    from needle_task.slm.launch import configure_kernel_cache
    if a.device == 'cuda': configure_kernel_cache()
    corpus = TokenCorpus(a.corpus, verify=True)
    model, checkpoint = load_checkpoint_model(a.checkpoint, device=a.device, context_limit=a.context)
    cfg = model.reader.cfg
    if (cfg.mem_chunks, cfg.chunk_size, getattr(cfg, 'evict_delay', 0)) != LAYOUT:
        raise ValueError('Unexpected SSA memory layout')
    autocast = lambda: (torch.autocast('cuda', dtype=torch.bfloat16)
                        if getattr(model, 'evaluation_precision', 'float32') == 'bfloat16' else nullcontext())
    model.eval(); stats = []
    for offset in range(0, len(corpus.tokens) - a.context + 1, a.context):
        ids, _, mask = (t.to(a.device) for t in corpus.batch(offset, 1, a.context, a.context))
        with torch.no_grad(), autocast():
            _, mem, *_ = model(ids, attention_mask=mask, phase=None, return_aux=True)
        stats.append(retention_probe.sequence_stats(mem.residents[0].cpu().numpy(), mem.decisions[0].cpu().numpy(),
                                                    cfg.window_chunks, cfg.chunk_size))
    a.output.mkdir(parents=True, exist_ok=True)
    np.savez(a.output/'overlap-by-step.npz', overlap=np.stack([s['window_overlap_by_step'] for s in stats]),
             survival=np.concatenate([s['survival'] for s in stats]))
    atomic_json(a.output/'summary.json', dict(
        checkpoint_sha256=model.evaluation_checkpoint_sha256, step=int(checkpoint['step']), window_chunks=cfg.window_chunks,
        gpu=torch.cuda.get_device_name() if a.device == 'cuda' else a.device, corpus_identity=corpus.identity,
        **retention_probe.summarize(stats)))


if __name__ == '__main__':
    main()
