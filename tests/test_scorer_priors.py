"""Scorer priors (2026-08-23): --scorer-age-gain (recency prior logit) and --scorer-pos-feats
(absolute slate positions), plus the recency_keep0 eviction control. Pins: (1) gain 1.0 on a
FRESH scorer is EXACTLY drop-oldest (the initialization claim); (2) both priors add NO
parameters when off (banked checkpoints load bit-exact); (3) keep0 never evicts chunk 0."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from needle_task.ssa import build_ssa_model  # noqa: E402
from needle_task.ssa_parallel import (TokenScorer, decide_recency, decide_recency_keep0,  # noqa: E402
                                      replay, sweep_decisions)


def _tiny():
    return build_ssa_model(vocab_size=31, pad_id=0, max_seq_len=256, n_layers=1, d_model=32,
                           n_heads=2, d_ff=64, dropout=0.0, chunk_size=4, mem_chunks=3,
                           window_chunks=1)


def test_age_gain_init_is_drop_oldest():
    torch.manual_seed(0)
    model = _tiny()
    scorer = TokenScorer(model.cfg, dim=16, layers=1, age_gain=1.0).eval()
    B, T = 3, 16
    feats = torch.randn(B, T, model.cfg.chunk_size, model.cfg.d_model) * 0.02
    with torch.no_grad():
        mem = sweep_decisions(scorer, feats, T, model.cfg)
    ref = replay(B, T, model.cfg, torch.device("cpu"), decide_recency(model.cfg.chunk_size))
    assert torch.equal(mem.decisions, ref.decisions), \
        f"gain 1.0 at init must BE drop-oldest\n{mem.decisions}\nvs\n{ref.decisions}"
    print("age-gain 1.0 at fresh init == decide_recency (exact decisions)")


def test_priors_off_add_no_parameters():
    model = _tiny()
    plain = TokenScorer(model.cfg, dim=16, layers=1)
    keys = set(plain.state_dict())
    assert "age_gain" not in keys and not any("posf" in k for k in keys), \
        "default-off priors must not change the state dict (banked checkpoints load strict)"
    primed = TokenScorer(model.cfg, dim=16, layers=1, age_gain=1.0, pos_feats=True)
    pkeys = set(primed.state_dict())
    assert "age_gain" in pkeys and "posf.weight" in pkeys
    print("priors off: state dict unchanged; on: age_gain + posf.weight present")


def test_pos_feats_flow_and_sweep():
    torch.manual_seed(1)
    model = _tiny()
    scorer = TokenScorer(model.cfg, dim=16, layers=1, pos_feats=True).eval()
    M, C, d = model.cfg.mem_chunks, model.cfg.chunk_size, model.cfg.d_model
    res, cand, win = torch.randn(2, M, C, d), torch.randn(2, 1, C, d), torch.randn(2, 1, C, d)
    with torch.no_grad():
        s0 = scorer(res, cand, win, slate_pos=torch.zeros(2, M + 1))
        s1 = scorer(res, cand, win, slate_pos=torch.linspace(0, 1, M + 1).expand(2, -1))
    assert not torch.allclose(s0, s1), "slate positions must reach the scores"
    feats = torch.randn(2, 16, C, d) * 0.02
    with torch.no_grad():
        mem = sweep_decisions(scorer, feats, 16, model.cfg)   # passes slate_pos internally
    assert mem.decisions.shape == (2, 16 - model.cfg.mem_chunks - model.cfg.window_chunks)
    print("pos-feats: positions move scores; sweep_decisions wires them through")


def test_keep0_never_evicts_chunk_zero():
    ids = torch.tensor([[0, 3, 5, 9], [1, 2, 4, 8], [0, 1, 2, 3]])
    pick = decide_recency_keep0(4)(0, 4, ids)
    assert pick.tolist() == [1, 0, 1], "evict the oldest chunk with id > 0"
    model = _tiny()
    mem = replay(2, 16, model.cfg, torch.device("cpu"), decide_recency_keep0(model.cfg.chunk_size))
    assert (mem.decisions != 0).all(), "chunk 0 must never be a victim"
    assert (mem.residents[:, -1] == 0).any(1).all(), "chunk 0 stays resident to the end"
    print("recency_keep0: chunk 0 protected end to end")


if __name__ == "__main__":
    test_age_gain_init_is_drop_oldest()
    test_priors_off_add_no_parameters()
    test_pos_feats_flow_and_sweep()
    test_keep0_never_evicts_chunk_zero()
