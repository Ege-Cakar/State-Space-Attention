"""H2O and TOVA as their papers run them: each matches an independent reference that
tracks per-layer (TOVA) or per-head (H2O) kept-position sets explicitly, and the native model where no
eviction occurs."""
import math
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm.kv_evict import BUDGET, eviction_settings
from needle_task.slm.kv_evict_paper import H2O, TOVA, _finish, _project, _scale, paper_forward
from needle_task.slm.models import LocalLM
from test_slm_models import tiny


def model(seed=3):
    torch.manual_seed(seed); return LocalLM(tiny('transformer')).eval()


def ids(n, seed=0):
    return torch.randint(1, 32, (1, n), generator=torch.Generator().manual_seed(seed))


def tova_reference(m, x_ids, budget):
    """Layer by layer: each layer's visible set grows by one token and drops its argmin when too large."""
    r, T = m.reader, x_ids.size(1); pos = torch.arange(T); x = r.tok_emb(x_ids)
    for block in r.blocks:
        q, k, v = _project(block, x, pos); visible, ys = [], []
        for t in range(T):
            visible.append(t)
            w = ((q[0, :, t:t + 1] @ k[0][:, visible].transpose(1, 2)) * _scale(block.attn)).softmax(-1)
            ys.append(w @ v[0][:, visible])
            if len(visible) > budget: visible.pop(int(w[:, 0].mean(0).argmin()))
        x = _finish(block, x, torch.cat(ys, 1)[None])
    return F.linear(r.norm(x), r.tok_emb.weight)


@pytest.mark.parametrize('fast', [False, True])
@pytest.mark.parametrize('budget', [5, 12, 40])
def test_tova_matches_reference_streamed_in_any_split(budget, fast):
    m, x = model(), ids(40)
    with torch.no_grad():
        ref = tova_reference(m, x, budget)
        torch.testing.assert_close(TOVA(m, budget, fast=fast).feed(x), ref, atol=1e-5, rtol=1e-5)
        d = TOVA(m, budget, fast=fast)
        parts = torch.cat([d.feed(x[:, :17]), d.feed(x[:, 17:18]), d.feed(x[:, 18:])], 1)
        torch.testing.assert_close(parts, ref, atol=1e-5, rtol=1e-5)
        full = budget < 40
        sizes = [t.size(2) for t in (d.K + d.V if fast and full else d.k + d.v)]
        assert set(sizes) == {budget + 1 if fast and full else min(40, budget)}
        if budget >= 40: torch.testing.assert_close(ref, m(x), atol=1e-5, rtol=1e-5)


def h2o_reference(m, prompt, steps):
    """Explicit per-(layer, head) sets of kept positions with accumulated scores; greedy decoding."""
    r, P = m.reader, prompt.size(1); K = int(0.2 * P) // 2; seq = prompt[0].tolist(); out = []
    kept, acc, recent = {}, {}, {}
    hist = {}                                                       # per layer: k, v of every position
    def run(tokens, start):
        pos = torch.arange(start, start + len(tokens)); x = r.tok_emb(torch.tensor([tokens]))
        for i, block in enumerate(r.blocks):
            q, k, v = _project(block, x, pos); a = block.attn
            hk, hv = hist.get(i, (k[0][:, :0], v[0][:, :0]))
            hk, hv = torch.cat([hk, k[0]], 1), torch.cat([hv, v[0]], 1); hist[i] = (hk, hv)
            ys = []
            for t, p in enumerate(pos.tolist()):
                heads = []
                for h in range(a.n_heads):
                    keys = list(range(p + 1)) if start == 0 else sorted(kept[i, h]) + [p]
                    w = ((q[0, h, t] @ hk[h, keys].T) * _scale(a)).softmax(-1)
                    heads.append(w @ hv[h, keys])
                    if start == 0:
                        for j, wj in zip(keys, w.tolist()): acc[i, h][j] = acc.setdefault((i, h), {}).get(j, 0) + wj
                    else:
                        for j, wj in zip(keys, w.tolist()): acc[i, h][j] = acc[i, h].get(j, 0) + wj
                        heavy = kept[i, h] - set(recent[i])
                        kept[i, h].remove(min(heavy, key=lambda j: acc[i, h][j])); kept[i, h].add(p)
                ys.append(torch.stack(heads)[:, None])
            if start == 0:
                for h in range(a.n_heads):
                    top = sorted(range(P - K), key=lambda j: -acc[i, h][j])[:K]
                    kept[i, h] = set(top) | set(range(P - K, P))
                recent[i] = list(range(P - K, P))
            else:
                recent[i] = recent[i][1:] + [p]
            x = _finish(block, x, torch.cat(ys, 1)[None])
        return F.linear(r.norm(x[:, -1:]), r.tok_emb.weight)[0, -1]
    logits = run(seq, 0)
    for s in range(steps):
        out.append(logits); token = int(logits.argmax()); seq.append(token); logits = run([token], P + s)
    return torch.stack(out)


def test_h2o_matches_reference_and_native_prefill():
    m, prompt = model(), ids(40, 1)
    with torch.no_grad():
        d = H2O(m); logits = [d.prefill(prompt)[0, -1]]
        torch.testing.assert_close(logits[0], m(prompt)[0, -1], atol=1e-5, rtol=1e-5)   # the prompt is read densely
        for _ in range(9): logits.append(d.step(logits[-1].argmax().view(1, 1))[0, -1])
        torch.testing.assert_close(torch.stack(logits), h2o_reference(m, prompt, 10), atol=1e-5, rtol=1e-5)
        assert all(t.size(2) == 2 * (int(0.2 * 40) // 2) for t in d.k + d.v)


def test_settings_and_refusals():
    assert eviction_settings('h2o') == dict(policy='h2o', **BUDGET)               # recorded results unchanged
    assert eviction_settings('tova_paper')['cache_fraction'] == 0.125
    with pytest.raises(ValueError):
        paper_forward(model(), ids(8), 'h2o_paper', context_limit=64)
    cfg = tiny('transformer'); cfg['reader']['attention_window'] = 8
    with pytest.raises(ValueError):
        TOVA(LocalLM(cfg), 4)


def test_evaluator_runs_paper_policies_and_records_settings(tmp_path):
    import json
    from needle_task.slm import evaluate
    from needle_task.slm.prepare import prepare_supervised_jsonl
    g = torch.Generator().manual_seed(0)
    for task, metric, length, answer in (('mqar', 'mqar_query_accuracy', 'fixed', 1),
                                          ('khop', 'khop_whole_sequence_exact', 'reference_length', 6)):
        rows = []
        for i in range(3):
            x = torch.randint(1, 32, (40,), generator=g).tolist()
            rows.append(dict(id=f'{task}{i}', task=task, input_ids=x, labels=[-100]*(40-answer)+x[40-answer:],
                             **({'query_indices': [39]} if task == 'mqar' else {})))
        (tmp_path/f'{task}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        prepare_supervised_jsonl(tmp_path/f'{task}.jsonl', tmp_path/task, format='tokens', tokenizer_name='symbols',
                                 tokenizer_revision='v1', split='test', vocab_size=32)
        common = dict(metric=metric, max_new_tokens=answer, context_limit=64, device='cpu', generation_length=length)
        for policy in ('h2o_paper', 'tova_paper'):
            if task == 'mqar' and policy == 'h2o_paper':
                with pytest.raises(ValueError): evaluate.evaluate_prepared(model(), tmp_path/task, kv_eviction=policy, **common)
                continue
            result = evaluate.evaluate_prepared(model(), tmp_path/task, kv_eviction=policy, **common)
            assert result['kv_eviction'] == eviction_settings(policy) and 0 <= result['score'] <= 1
