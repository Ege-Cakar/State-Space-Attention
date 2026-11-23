"""Re-scoring the scorer's decisions in slices gives the same gradients as one pass: a tiny SSA on CPU.

    python experiments/diagnostics/slice_gradient_check.py --output O

One update on 2 rows of 1,024 tokens, hard and soft phase, float64 and float32: the gradients of one pass over
all decisions (slice 2048) against slices of 64, 8 and 2. O/result.json holds, per case, the largest relative
difference over all gradient tensors, max |a - b| / max |a|.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import experiments.token_train as token_train  # noqa: E402
from experiments.diagnostics import cost_grid  # noqa: E402
from needle_task import ssa_parallel  # noqa: E402
from needle_task.slm.models import make_model  # noqa: E402

ssa_parallel.FLEX_ENABLED = False
cost_grid.SHAPES['tiny'], cost_grid.VOCAB = (2, 64, 4, 128), 512
original = token_train.checkpointed_batched_scorer


def gradients(size, kind, dtype):
    torch.manual_seed(100)
    model = make_model(cost_grid.configs('tiny', 1024)[1]).to(dtype).train()
    ids = torch.randint(1, 512, (2, 1024), generator=torch.Generator().manual_seed(1))
    token_train.checkpointed_batched_scorer = lambda s, f, m, c: original(s, f, m, c, max_batch_steps=size)
    phase = dict(ste_centered=True, sample_temp=1.)
    if kind == 'soft': phase.update(sample_temp=0., anneal=(.5, .05 ** .5, 0., 1., None, False))
    torch.manual_seed(7)  # same sampled evictions and dropout masks in every run
    logits = model(ids, phase=phase, grad_checkpoint=True)
    F.cross_entropy(logits[:, :-1].float().reshape(-1, 512), ids[:, 1:].reshape(-1)).backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0]); parser.add_argument('--output', required=True)
    out = Path(parser.parse_args().output); out.mkdir(parents=True, exist_ok=True); rows = []
    for dtype in (torch.float64, torch.float32):
        for kind in ('hard', 'soft'):
            a = gradients(2048, kind, dtype)
            for size in (64, 8, 2):
                b = gradients(size, kind, dtype)
                assert a.keys() == b.keys()
                worst = max(float((a[n] - b[n]).abs().max() / a[n].abs().max().clamp_min(1e-30)) for n in a)
                rows.append(dict(dtype=str(dtype)[6:], phase=kind, slice=size, largest_relative_difference=worst))
                print(rows[-1], flush=True)
    (out/'result.json').write_text(json.dumps(rows, indent=1)+'\n')
