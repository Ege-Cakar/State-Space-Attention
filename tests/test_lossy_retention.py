"""Hop-level retention: exact BFS semantics on a hand-built membership, and the batched metric on a tiny SSA model."""
import torch
from needle_task import ssa_parallel as sp
from needle_task.config import DataConfig
from needle_task.data import NeedleDataset, Tokenizer
from needle_task.lossy_retention import hop_level, needle_hops, readable, summarize
from needle_task.ssa_semi import build_semi_model
from experiments.grpo_train import oracle_keep_from_spans
from test_training_compatibility import ROOT


def membership(T, M, rows):
    residents = torch.full((T, M), -1, dtype=torch.long)
    valid = torch.zeros(T, M, dtype=torch.bool)
    for step, chunks in rows.items():
        residents[step, :len(chunks)] = torch.tensor(chunks); valid[step, :len(chunks)] = True
    return residents, valid


def test_hop_levels_on_a_hand_built_membership():
    residents, valid = membership(8, 2, {7: [3], 3: [1], 1: [0]})
    assert readable(residents, valid, 7, 1) == {3, 6, 7}
    assert hop_level(residents, valid, 1, {6}, 7, 4) == 0            # window
    assert hop_level(residents, valid, 1, {3}, 7, 4) == 0            # resident
    assert hop_level(residents, valid, 1, {2}, 7, 4) == 1            # chunk 3's window held 2 when 3 was processed
    assert hop_level(residents, valid, 1, {1}, 7, 4) == 1            # resident of step 3
    assert hop_level(residents, valid, 1, {0}, 7, 4) == 2            # 7 -> 3 -> 1 -> 0 via step 1's resident/window
    assert hop_level(residents, valid, 1, {0}, 7, 1) == 2            # capped: beyond = max_hops + 1
    lone_residents, lone_valid = membership(8, 2, {})                # window chain only: hops = distance
    assert hop_level(lone_residents, lone_valid, 1, {0}, 7, 10) == 6   # 7 reads 6 at hop 0, then one chunk per hop
    assert hop_level(lone_residents, lone_valid, 1, {0}, 7, 3) == 4
    s = summarize([0, 0, 1, 2, 5], [True, True, True, False, False], 4)
    assert s["frac_hop0"] == .4 and s["acc_hop0"] == 1 and s["frac_hop1"] == .2 and s["acc_hop2"] == 0
    assert s["frac_beyond"] == .2 and s["frac_reachable_lossy"] == .4 and s["mean_hops_when_lost"] == (1 + 2 + 5) / 3


def test_needle_hops_under_oracle_and_recency_memberships(tmp_path):
    torch.manual_seed(0); torch.set_num_threads(1)
    cfg = DataConfig(task="assoc_recall", context_length=96, num_pairs=6, num_triggered=2, key_length=2, value_length=2,
                     pair_gap=(0, 4), train_examples=40, val_examples=8, max_seq_len=128)
    tok = Tokenizer(cfg)
    model, scorer = build_semi_model(pad_id=tok.pad_id, vocab_size=tok.vocab_size, max_seq_len=128, n_layers=1, d_model=32,
                                     n_heads=2, d_ff=64, dropout=0., chunk_size=4, mem_chunks=2, window_chunks=1, scorer_dim=16)
    ds = NeedleDataset(cfg, "val", tok)
    C = model.cfg.chunk_size

    def oracle(ids):
        items = [ds[i] for i in range(ids.size(0))]
        keep = oracle_keep_from_spans([it["needle_spans"] for it in items], C, ids.device)
        return sp.replay(ids.size(0), sp.n_chunks(ids.size(1), C), model.cfg, ids.device, sp.decide_oracle(keep, C))

    def recency(ids):                                                 # always drop the oldest resident
        T = sp.n_chunks(ids.size(1), C)
        return sp.replay(ids.size(0), T, model.cfg, ids.device, lambda e, k, full_ids: torch.zeros(ids.size(0), dtype=torch.long))  # slot 0 = oldest

    forward = lambda ids, mem: sp.forward_parallel(model, ids, mem, use_flex=False)
    o = needle_hops(model, ds, "cpu", 8, oracle, max_hops=4, batch_size=8, forward=forward)   # one batch: the oracle closure indexes ds from 0
    assert o["examples"] == 8 and o["frac_hop0"] == 1.0 and 0 <= o["exact"] <= 1
    r = needle_hops(model, ds, "cpu", 8, recency, max_hops=4, batch_size=4, forward=forward)
    assert r["frac_hop0"] < 1.0 and abs(sum(r[f"frac_hop{k}"] for k in range(5)) + r["frac_beyond"] - 1) < 1e-9
    assert r["frac_reachable_lossy"] + r["frac_hop0"] + r["frac_beyond"] == 1.0


def test_needle_locality_logs_hop_metrics_consistently(tmp_path):
    """The per-epoch retention block reports per-example hop shares that sum to one and agree with needle_hops."""
    import sys
    sys.path.insert(0, str(ROOT))
    from experiments.parallel_train import needle_locality
    torch.manual_seed(0); torch.set_num_threads(1)
    cfg = DataConfig(task="assoc_recall", context_length=96, num_pairs=6, num_triggered=2, key_length=2, value_length=2,
                     pair_gap=(0, 4), train_examples=40, val_examples=8, max_seq_len=128)
    tok = Tokenizer(cfg)
    model, scorer = build_semi_model(pad_id=tok.pad_id, vocab_size=tok.vocab_size, max_seq_len=128, n_layers=1, d_model=32,
                                     n_heads=2, d_ff=64, dropout=0., chunk_size=4, mem_chunks=2, window_chunks=1, scorer_dim=16)
    ds = NeedleDataset(cfg, "val", tok); C = 4
    fifo = lambda ids: sp.replay(ids.size(0), sp.n_chunks(ids.size(1), C), model.cfg, ids.device,
                                 lambda e, k, full_ids: torch.zeros(ids.size(0), dtype=torch.long))
    loc = needle_locality(model, ds, "cpu", 8, fifo)
    keys = ("hop0", "hop1", "hop2", "hop3plus", "beyond")
    assert all(f"needle_{k}" in loc and f"acc_{k}" in loc for k in keys) and "needle_memory" in loc
    assert abs(sum(loc[f"needle_{k}"] for k in keys) - 1) < 1e-9
    forward = lambda ids, mem: sp.forward_parallel(model, ids, mem, use_flex=False)
    hops = needle_hops(model, ds, "cpu", 8, fifo, max_hops=6, batch_size=8, forward=forward)
    assert loc["needle_hop0"] == hops["frac_hop0"] and loc["needle_beyond"] == hops["frac_beyond"]
    oracle = needle_locality(model, ds, "cpu", 8, fifo, oracle=True)
    assert oracle["needle_hop0"] == 1.0 and oracle["needle_memory"] > 0
