"""Held-out perplexity of a 400M SSA with its learned retention rule replaced, at evaluation only, by a fixed rule.

Each window is read four ways by the same weights: its own learned memberships through the evaluator's forward
('learned'); the same memberships through the forced read ('learned_forced_path', the path control: it equals
'learned' up to kernel numerics); 'swa', the 34 most recent chunks; 'sink1_swa', chunk 0 plus the 33 most recent
(needle_task/slm/retention_probe.py: forced_membership, read_with). Keys keep their original positions. Windows and
targets are evaluate.heldout_nll's (consecutive context-token windows, the last one partial).

    python experiments/diagnostics/forced_retention.py --checkpoint CK --corpus D/language-test --contexts 2048 8192 \
        --rules swa sink1_swa --output OUT

Writes OUT/<context>.npz (summed NLL per window position for every reading, and target counts) and OUT/summary.json.
"""
import argparse
from contextlib import nullcontext
import math
from pathlib import Path

LAYOUT = (34, 16, 1, 0)   # memory chunks, chunk size, window chunks, eviction delay of the 400M SSA
BUCKET = 512


def policy_nll(model, corpus, context, rules, device):
    """Per-position summed NLL for every reading: {name: float64 [context]} and the target counts [context]."""
    import torch
    from torch.nn import functional as F
    from needle_task.slm.retention_probe import forced_membership, read_with
    cfg = model.reader.cfg; T = context // cfg.chunk_size
    autocast = lambda: (torch.autocast('cuda', dtype=torch.bfloat16) if model.evaluation_precision == 'bfloat16'
                        else nullcontext())
    names = ('learned', 'learned_forced_path', *rules)
    nll = {n: torch.zeros(context, dtype=torch.float64) for n in names}; targets = torch.zeros(context, dtype=torch.long)
    forced = {r: forced_membership(r, 1, T, cfg, device) for r in rules}
    model.eval()
    for offset in range(0, len(corpus.tokens), context):
        count = min(context, len(corpus.tokens) - offset)
        ids, labels, mask = (t.to(device) for t in corpus.batch(offset, 1, context, count))
        shifted = labels[0, 1:]; valid = shifted != -100

        def add(name, logits):
            loss = F.cross_entropy(logits[0, :-1].float(), shifted.clamp(min=0), reduction='none')
            nll[name][1:] += torch.where(valid, loss, 0.).double().cpu()
        with torch.no_grad(), autocast():
            logits, mem, *_ = model(ids, attention_mask=mask.bool(), phase=None, grad_checkpoint=False, return_aux=True)
            add('learned', logits); del logits
            add('learned_forced_path', read_with(model, ids, mem))
            for r in rules: add(r, read_with(model, ids, forced[r]))
        targets[1:] += valid.cpu()
    return nll, targets


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True); p.add_argument('--corpus', required=True)
    p.add_argument('--contexts', type=int, nargs='+', required=True)
    p.add_argument('--rules', nargs='+', choices=('swa', 'sink1_swa'), required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    import numpy as np
    import torch
    from needle_task.slm.data import TokenCorpus, atomic_json
    from needle_task.slm.evaluate import load_checkpoint_model
    from needle_task.slm.launch import configure_kernel_cache
    if a.device == 'cuda': configure_kernel_cache()
    corpus = TokenCorpus(a.corpus, verify=True)
    model, checkpoint = load_checkpoint_model(a.checkpoint, device=a.device, context_limit=max(a.contexts))
    cfg = model.reader.cfg
    if (cfg.mem_chunks, cfg.chunk_size, cfg.window_chunks, getattr(cfg, 'evict_delay', 0)) != LAYOUT:
        raise ValueError('Unexpected SSA memory layout')
    a.output.mkdir(parents=True, exist_ok=True)
    summary = dict(checkpoint_sha256=model.evaluation_checkpoint_sha256, step=int(checkpoint['step']),
                   gpu=torch.cuda.get_device_name() if a.device == 'cuda' else a.device,
                   precision=model.evaluation_precision, corpus_identity=corpus.identity, results={})
    for context in a.contexts:
        nll, targets = policy_nll(model, corpus, context, a.rules, a.device)
        np.savez(a.output/f'{context}.npz', targets=targets.numpy(), **{k: v.numpy() for k, v in nll.items()})
        n = targets.sum().item()
        r = summary['results'][str(context)] = {k: dict(nll=float(v.sum()), perplexity=math.exp(v.sum().item()/n),
            perplexity_by_position={f'{s}-{s+BUCKET}': math.exp(v[s:s+BUCKET].sum().item()/targets[s:s+BUCKET].sum().item())
                                    for s in range(0, context, BUCKET)}) for k, v in nll.items()}
        r['targets'] = n
        r['path_control_relative_nll_difference'] = abs(r['learned_forced_path']['nll'] - r['learned']['nll'])/r['learned']['nll']
        print(context, {k: v['perplexity'] for k, v in r.items() if isinstance(v, dict)}, flush=True)
    atomic_json(a.output/'summary.json', summary)


if __name__ == '__main__':
    main()
