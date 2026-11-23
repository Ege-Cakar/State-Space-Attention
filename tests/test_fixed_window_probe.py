"""Scorer-bypassed layouts: content-blind memory obeys the lossy bookkeeping, a sliding window reads the same
whatever the memory/window split, and a memory that never fills is full attention."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm.fixed_window_probe import membership, read_layout, reader_view
from needle_task.slm.models import LocalLM
from test_slm_models import tiny

C, T = 2, 24


def setup(seed=3):
    torch.manual_seed(seed)
    model = LocalLM(tiny('ssa')).eval()
    torch.nn.init.normal_(model.reader.seg, 0., 1.)
    return model, torch.randint(0, 32, (1, T * C))


def test_view_shares_weights_and_leaves_the_model_layout_alone():
    model, _ = setup(); before = model.reader.cfg
    view = reader_view(model, 7, 3)
    assert (view.cfg.mem_chunks, view.cfg.window_chunks, view.cfg.seg_bias) == (7, 3, False)
    assert model.reader.cfg is before and before.seg_bias and view.tok.weight is model.reader.tok.weight


@pytest.mark.parametrize('rule', ['random', 'reservoir'])
@pytest.mark.parametrize('M,w', [(4, 1), (6, 3), (3, 9)])
def test_content_blind_memory_is_lossy_distinct_and_seeded(M, w, rule):
    model, _ = setup(); cfg = reader_view(model, M, w).cfg
    mem = membership(rule, T, cfg, 'cpu', 5); res = mem.residents[0]
    assert torch.equal(res, membership(rule, T, cfg, 'cpu', 5).residents[0])
    assert not torch.equal(res, membership(rule, T, cfg, 'cpu', 6).residents[0])
    assert not torch.equal(res, membership('recency', T, cfg, 'cpu', 0).residents[0])
    gone = set()
    for t in range(T):
        held = res[t][res[t] >= 0].tolist()
        assert len(set(held)) == len(held) == min(max(t - w, 0), M) and all(c < t - w for c in held)
        assert not gone & set(held)                                     # an evicted chunk never returns
        if t: gone |= set(res[t - 1][res[t - 1] >= 0].tolist()) - set(held)


def test_sliding_window_reads_the_same_under_any_split():
    model, ids = setup()
    with torch.no_grad():
        a = read_layout(model, ids, 6, 1, 'recency')
        for M, w in ((4, 3), (1, 6)):
            assert torch.allclose(read_layout(model, ids, M, w, 'recency'), a, atol=1e-5)
        assert (read_layout(model, ids, 6, 1, 'random') - a).abs().max() > 1e-4


def test_unfilled_memory_is_full_attention_under_any_rule_and_split():
    model, ids = setup()
    with torch.no_grad():
        full = read_layout(model, ids, T - 2, 1, 'recency')
        assert torch.allclose(read_layout(model, ids, T - 4, 3, 'random'), full, atol=1e-5)
        assert torch.allclose(read_layout(model, ids, T - 4, 3, 'random', cap=T * C), full, atol=1e-5)
        assert (read_layout(model, ids, 4, 1, 'recency') - full).abs().max() > 1e-4


def test_reservoir_is_uniform_over_the_past_and_random_eviction_is_recent():
    """At the last step, reservoir holds every eligible chunk with probability M / eligible; uniform random
    eviction holds the newest eligible chunk with probability M / (M + 1) and the first chunks almost never."""
    model, _ = setup(); M, w, steps, seeds = 4, 1, 80, 3000
    cfg = reader_view(model, M, w).cfg; eligible = steps - 1 - w
    held = {rule: torch.zeros(eligible) for rule in ('random', 'reservoir')}
    for rule in held:
        for seed in range(seeds):
            held[rule][membership(rule, steps, cfg, 'cpu', seed).residents[0, -1]] += 1
    share = held['reservoir'] / seeds
    assert (share - M / eligible).abs().max() < 4 * (M / eligible / seeds) ** .5 + 1e-3     # 4 standard errors
    recent = held['random'] / seeds
    assert abs(recent[-1] - M / (M + 1)) < .03 and recent[:eligible // 2].max() < .01
