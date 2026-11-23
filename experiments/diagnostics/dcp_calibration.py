"""Choose DCP's sparsity weight gamma by a rule fixed before training.

Each calibration run is the DCP pilot with its alpha schedule compressed into 390 updates, stopped after those
390 updates, at one gamma. For each run, DCP's own rule is applied with hard gates to the first 32 training rows of
at least 8,000 tokens of the mixed-task corpus, and the tokens each layer keeps at the last position are counted
(BF16, as evaluated, and FP32). The rule: gamma = argmin |ln(kept_mean_bf16 / 576)|, and no decision if the best
value is off by more than a factor of 2. Each run also checks that the streaming decoder with an unreachable cap
reproduces the full-sequence forward on one 2,048-token row.

    python experiments/diagnostics/dcp_calibration.py --checkpoint CK ... --corpus D/refine-allfresh/data/joint-s100 --output OUT

Writes OUT/result.json: per gamma the measurements, and the decision (or no decision, and exit 1).
"""
import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from needle_task.learned_eviction import dcp_hard  # noqa: E402
from needle_task.slm.data import ExampleCorpus, atomic_json  # noqa: E402
from needle_task.slm.kv_learned_eviction import LearnedEvictionDecoder  # noqa: E402
from needle_task.slm.models import make_model  # noqa: E402

ROWS, MIN_LENGTH, TARGET, MAX_RATIO, PARITY_LENGTH = 32, 8000, 576, 2., 2048


def kept(model, corpus, rows, precision, device):
    """Tokens DCP's hard rule keeps at the last position of each row, per layer: [rows][layers]."""
    out = []
    for i in rows:
        ids = torch.tensor(corpus.tokens[int(corpus.offsets[i]):int(corpus.offsets[i+1])].astype('int64'), device=device)[None]
        r = model.reader; valid = torch.ones_like(ids, dtype=torch.bool)
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=precision == 'bfloat16'):
            x = r.tok_emb(ids); layer = []
            for block in r.blocks:
                layer.append(int(dcp_hard(block.eviction.logits(block.attn_norm(x)))[0, -1].sum()))
                x, _ = r._block(block, x, valid)
        out.append(layer)
    return out


def measure(path, corpus, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = make_model(ck['config']['model']); model.load_state_dict(ck['model']); model.to(device).eval()
    lengths = np.diff(np.asarray(corpus.offsets, dtype=np.int64))
    rows = np.nonzero(lengths >= MIN_LENGTH)[0][:ROWS]
    out = dict(gamma=model.reader.eviction['gamma'], step=ck['step'], rows=[int(i) for i in rows])
    for precision in ('bfloat16', 'float32'):
        k = kept(model, corpus, rows, precision, device); flat = [v for layer in k for v in layer]
        out[precision] = dict(kept_mean=sum(flat)/len(flat), kept_min=min(flat), kept_max=max(flat),
                              per_layer_mean=[sum(row[l] for row in k)/len(k) for l in range(len(k[0]))])
    i = int(np.nonzero(lengths >= PARITY_LENGTH)[0][0])
    ids = torch.tensor(corpus.tokens[int(corpus.offsets[i]):int(corpus.offsets[i])+PARITY_LENGTH].astype('int64'), device=device)[None]
    for precision in ('bfloat16', 'float32'):
        model.evaluation_precision = precision
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=precision == 'bfloat16'):
            full = model(ids, attention_mask=torch.ones_like(ids, dtype=torch.bool)).float()
            streamed = LearnedEvictionDecoder(model, cap=10**6).run(ids, all_logits=True).float()
        out['parity_'+precision] = dict(max_abs_logit_diff=float((full-streamed).abs().max()),
                                       argmax_agreement=float((full.argmax(-1) == streamed.argmax(-1)).float().mean()))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--checkpoint', action='append', required=True); p.add_argument('--corpus', required=True)
    p.add_argument('--output', required=True, type=Path); p.add_argument('--device', default='cuda')
    a = p.parse_args(argv)
    corpus = ExampleCorpus(a.corpus, verify=True)
    results = [measure(path, corpus, a.device) for path in a.checkpoint]
    score = lambda r: abs(math.log(r['bfloat16']['kept_mean'] / TARGET))
    best = min(results, key=score)
    decision = dict(rule=f'argmin |ln(kept_mean_bf16 / {TARGET})| over gammas; no decision beyond a factor of {MAX_RATIO:g}',
                    candidates={str(r['gamma']): r['bfloat16']['kept_mean'] for r in results},
                    gamma=best['gamma'] if score(best) <= math.log(MAX_RATIO) else None)
    a.output.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output/'result.json', dict(runs=results, decision=decision))
    print(decision)
    if decision['gamma'] is None: raise SystemExit('No gamma within the allowed ratio')


if __name__ == '__main__':
    main()
