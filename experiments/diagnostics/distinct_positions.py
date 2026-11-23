"""Distinct context positions a DCP / DMS model keeps at the end of a prompt.

SSA keeps one set of 576 positions shared by all layers and heads; DCP keeps one set per layer (shared by its
heads), DMS one per (layer, head). The evaluation decoder (needle_task.slm.kv_learned_eviction, cap 576) reads the
first 5 prompts of every --mkvt test set and the first 2 of every --ruler test set; at the end of each prompt we
count the positions the next query may read: per head, the union over a layer's heads, and the union over the whole
model, both after the cap ('kept') and under the method's own rule ('rule', what it keeps without the cap).

    python experiments/diagnostics/distinct_positions.py --checkpoint CK --mkvt TEST_SET ... --ruler TEST_SET ... --output OUT

Writes OUT/result.json: one row per prompt, and per kind of test set the mean, max and min of every count.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from needle_task.slm.data import ExampleCorpus, atomic_json  # noqa: E402
from needle_task.slm.evaluate import _records, load_checkpoint_model  # noqa: E402
from needle_task.slm.kv_learned_eviction import LearnedEvictionDecoder  # noqa: E402

ROWS = dict(mkvt=5, ruler=2)  # prompts read per test set


def memberships(d):
    """(rule, kept) bool [L, H, n]: cached positions the next query (at d.length) may read."""
    rule, kept = [], []
    H = d.reader.cfg.n_heads; keys = torch.arange(d.length, device=d.score[0].device)
    for i in range(len(d.reader.blocks)):
        if d.method == 'dcp':
            own = (d.score[i] > 0)[None].expand(H, -1); removed = d.removed[i][None].expand(H, -1)
        else:
            flagged = F.pad(d.score[i][:, 1:] > 0, (0, 1), value=False)
            own = ~(flagged & (d.length - keys > d.e['window'])); removed = d.removed[i]
        rule.append(own); kept.append(own & ~removed)
    return torch.stack(rule), torch.stack(kept)


def counts(mask):
    per_head, per_layer = mask.sum(-1).float(), mask.any(1).sum(-1).float()
    return dict(per_head_mean=float(per_head.mean()), per_head_max=int(per_head.max()),
                per_layer_union_mean=float(per_layer.mean()), per_layer_union_max=int(per_layer.max()),
                model_union=int(mask.any((0, 1)).sum()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--checkpoint', required=True); p.add_argument('--output', required=True, type=Path)
    p.add_argument('--mkvt', action='append', default=[]); p.add_argument('--ruler', action='append', default=[])
    p.add_argument('--device', default='cuda'); p.add_argument('--context', type=int, default=8192)
    a = p.parse_args(argv)
    model, _ = load_checkpoint_model(a.checkpoint, device=a.device, context_limit=a.context); model.eval()
    rows = []
    for kind, path in [(k, path) for k in ROWS for path in getattr(a, k)]:
        corpus = ExampleCorpus(path); records = _records(corpus)
        for r in range(ROWS[kind]):
            start, P = int(corpus.offsets[r]), records[r]['prompt_length']
            ids = torch.tensor(corpus.tokens[start:start+P].astype('int64'), device=a.device)[None]
            with torch.no_grad():
                d = LearnedEvictionDecoder(model); d.run(ids)
                rule, kept = memberships(d)
            rows.append(dict(kind=kind, test_set=Path(path).parent.name, row=r, length=P, rule=counts(rule), kept=counts(kept)))
            print(json.dumps(rows[-1]), flush=True)
    summary = {}
    for kind in {row['kind'] for row in rows}:
        for part in ('rule', 'kept'):
            for key in rows[0][part]:
                values = [row[part][key] for row in rows if row['kind'] == kind]
                summary[f'{kind}_{part}_{key}'] = dict(mean=sum(values)/len(values), max=max(values), min=min(values))
    a.output.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output/'result.json', dict(rows=rows, summary=summary, layers=len(model.reader.blocks),
                                             heads=model.reader.cfg.n_heads))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
