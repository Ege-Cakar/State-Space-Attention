"""retention_probe statistics on traces from the real bookkeeping (ssa_parallel.replay): a drop-oldest policy
must read as a sliding window (overlap 1, every chunk kept exactly M steps), and a drop-the-candidate policy
as the opposite (memory frozen on the first M chunks)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from needle_task.ssa_parallel import replay
from needle_task.slm import retention_probe as rp

M, W, C, T = 4, 1, 16, 300


def trace(drop):
    mem = replay(1, T, SimpleNamespace(mem_chunks=M, window_chunks=W), 'cpu', lambda e, k, ids: drop(ids))
    return mem.residents[0].numpy(), mem.decisions[0].numpy()


def test_drop_oldest_is_a_sliding_window():
    s = rp.sequence_stats(*trace(lambda ids: ids.argmin(1)), W, C)
    assert np.all(s['window_overlap_by_step'] == 1) and s['drop_oldest'] == 1 and s['drop_candidate'] == 0
    assert np.all(s['survival'] == M) and s['survival'].size == T - W - rp.SURVIVAL_HORIZON - M
    assert s['age_counts'][1:].sum() == 0 and s['first_chunk_resident'] == 0
    summary = rp.summarize([s, s])
    assert summary['window_overlap'] == 1 and summary['survival_steps_share']['1-33'] == 1   # M = 4 < 34


def test_drop_candidate_freezes_the_first_chunks():
    s = rp.sequence_stats(*trace(lambda ids: torch.full((ids.size(0),), M)), W, C)
    assert s['drop_candidate'] == 1 and np.all(s['survival'] == 0) and s['first_chunk_resident'] == 1
    assert s['window_overlap_by_step'][-1] == 0


def test_forced_rules():
    cfg = SimpleNamespace(mem_chunks=M, window_chunks=W, chunk_size=C)
    swa = rp.forced_membership('swa', 1, T, cfg, 'cpu')
    s = rp.sequence_stats(swa.residents[0].numpy(), swa.decisions[0].numpy(), W, C)
    assert np.all(s['window_overlap_by_step'] == 1) and np.all(s['survival'] == M)
    sink = rp.forced_membership('sink1_swa', 1, T, cfg, 'cpu')
    s = rp.sequence_stats(sink.residents[0].numpy(), sink.decisions[0].numpy(), W, C)
    assert s['first_chunk_resident'] == 1 and np.all(s['survival'] == M - 1)
    assert np.allclose(s['window_overlap_by_step'], (M - 1) / M)
    with pytest.raises(KeyError): rp.forced_membership('fifo', 1, T, cfg, 'cpu')


def test_forced_read_reproduces_the_native_forward_and_changes_with_the_rule():
    from dataclasses import asdict
    from needle_task.ssa import SSAConfig
    from needle_task.slm.models import make_model
    torch.manual_seed(0)
    model = make_model(dict(architecture='ssa', reader=asdict(SSAConfig(
        vocab_size=32, d_model=16, n_layers=2, n_heads=4, d_ff=32, max_seq_len=64, dropout=0.,
        chunk_size=2, mem_chunks=2, window_chunks=1)), scorer=dict(dim=8, layers=1, age_gain=0., pos_feats=False))).eval()
    ids = torch.randint(0, 32, (1, 64))
    with torch.no_grad():
        logits, mem, *_ = model(ids, attention_mask=torch.ones_like(ids, dtype=torch.bool), phase=None, return_aux=True)
        assert mem.E > 0
        assert torch.allclose(rp.read_with(model, ids, mem), logits, atol=1e-5)
        swa = rp.read_with(model, ids, rp.forced_membership('swa', 1, 32, model.reader.cfg, 'cpu'))
    assert torch.allclose(swa[:, :8], logits[:, :8], atol=1e-5)          # before the first eviction
    assert not torch.allclose(swa, logits, atol=1e-3) or torch.equal(mem.residents,
        rp.forced_membership('swa', 1, 32, model.reader.cfg, 'cpu').residents)


def test_layout_and_contiguity_guards():
    res, dec = trace(lambda ids: ids.argmin(1))
    bad = res.copy(); bad[50, 0] = 49                       # chunk 49 cannot be resident at step 50 (window w=1)
    with pytest.raises(ValueError, match='not yet eligible'): rp.sequence_stats(bad, dec, W, C)
    gap = res.copy(); gap[M + W + 2, :] = [0, 1, 2, 3]       # chunk 0 reappears after its eviction
    with pytest.raises(ValueError): rp.sequence_stats(gap, dec, W, C)
