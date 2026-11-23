"""Memory-slot-to-window conversion: k = 0 is the native read, k = M a sliding window
without segment bias, and every k in between keeps the highest-scoring old residents plus the k chunks just
past the window, read without segment bias."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm.models import LocalLM
from needle_task.slm.retention_probe import forced_membership, read_with
from needle_task.slm.window_conversion import converted_membership, memory_seg_keep, read_converted, resident_scores
from test_slm_models import tiny

M, W, C, T = 4, 1, 2, 24


def setup(seed=3, layers=2):
    torch.manual_seed(seed)
    cfg = tiny('ssa'); cfg['reader'].update(mem_chunks=M, window_chunks=W, n_layers=layers)
    model = LocalLM(cfg).eval()
    torch.nn.init.normal_(model.reader.seg, 0., 1.)                    # a segment bias large enough to matter
    for p in model.scorer.parameters(): torch.nn.init.normal_(p, 0., 0.5)  # content-driven, non-FIFO decisions
    ids = torch.randint(0, 32, (1, T * C))
    with torch.no_grad():
        _, mem, _, _, scores = model(ids, attention_mask=torch.ones_like(ids, dtype=torch.bool), return_aux=True)
    return model, ids, mem, scores.permute(1, 0, 2)


def test_resident_scores_follow_the_latest_decision():
    _, _, mem, scores = setup()
    assert mem.E == T - W - M
    assert not torch.equal(mem.decisions[0], torch.arange(mem.E))        # the policy is not drop-oldest
    assert torch.equal(mem.residents[:, W + M + 1:], mem.cands.gather(2, mem.keep)[:, :-1])
    cur = resident_scores(mem, scores)
    assert torch.equal(cur[:, W + M + 1:], scores.gather(2, mem.keep)[:, :-1]) and not cur[:, :W + M + 1].any()


@pytest.mark.parametrize('k', range(M + 1))
def test_membership_keeps_top_scored_old_residents_and_adds_the_recent_chunks(k):
    model, _, mem, scores = setup()
    new, kept = converted_membership(mem, scores, k, model.reader.cfg)
    cur = resident_scores(mem, scores)[0]
    for t in range(T):
        native = {c: cur[t, j].item() for j, c in enumerate(mem.residents[0, t].tolist()) if mem.valid[t, j]}
        old = sorted((c for c in native if c < t - W - k), key=lambda c: -native[c])[:M - k]
        recent = [c for c in range(t - W - k, t - W) if c >= 0]
        held = new.residents[0, t][new.valid[t]].tolist()
        assert sorted(held) == sorted(old + recent) and len(set(held)) == len(held) <= M
        assert sorted(new.residents[0, t][kept[0, t]].tolist()) == sorted(old)
        assert torch.equal(new.residents[0, t][kept[0, t]], mem.residents[0, t][kept[0, t]])   # same slot, same bias
        assert (new.residents[0, t][~new.valid[t]] == -1).all()


def test_no_conversion_is_the_native_read():
    model, ids, mem, scores = setup()
    new, kept = converted_membership(mem, scores, 0, model.reader.cfg)
    assert torch.equal(new.residents, mem.residents) and torch.equal(new.valid, mem.valid)
    assert torch.equal(kept[0], mem.valid)
    with torch.no_grad():
        assert torch.allclose(read_converted(model, ids, mem, scores, 0)[0], read_with(model, ids, mem), atol=1e-6)


def test_full_conversion_is_a_sliding_window_without_segment_bias():
    model, ids, mem, scores = setup()
    plain = copy.deepcopy(model); plain.reader.seg.data.zero_()
    with torch.no_grad():
        logits, kept = read_converted(model, ids, mem, scores, M)
        window = read_with(plain, ids, forced_membership('swa', 1, T, model.reader.cfg, 'cpu'))
        assert not kept.any() and torch.allclose(logits, window, atol=1e-5)
        assert not torch.allclose(read_with(model, ids, forced_membership('swa', 1, T, model.reader.cfg, 'cpu')), window, atol=1e-3)


@pytest.mark.parametrize('k', range(1, M))
def test_partial_conversion_drops_the_bias_only_on_converted_slots(k):
    """Reference: the converted membership read by a model whose segment bias is zeroed on the converted slots
    of one step at a time (the mask is per step, the parameter is per slot). One layer, so a step's output does
    not depend on the bias other steps were read with."""
    model, ids, mem, scores = setup(layers=1)
    new, kept = converted_membership(mem, scores, k, model.reader.cfg)
    with torch.no_grad():
        logits = read_converted(model, ids, mem, scores, k)[0]
        for t in range(T):
            ref = copy.deepcopy(model)
            ref.reader.seg.data.view(M, -1)[~kept[0, t]] = 0
            assert torch.allclose(logits[0, t * C:(t + 1) * C], read_with(ref, ids, new)[0, t * C:(t + 1) * C], atol=1e-5)
        with memory_seg_keep(torch.ones_like(kept)):
            assert not torch.allclose(read_with(model, ids, new), logits, atol=1e-3)


def test_unbound_cap_changes_nothing_and_full_conversion_ignores_a_binding_cap():
    model, ids, mem, scores = setup()
    with torch.no_grad():
        for k in (0, 2, M):
            assert torch.allclose(read_converted(model, ids, mem, scores, k, cap=T * C)[0],
                                  read_converted(model, ids, mem, scores, k)[0], atol=1e-6)
        cap = (W + M) * C                                               # every key of the full conversion is inside it
        assert torch.allclose(read_converted(model, ids, mem, scores, M, cap=cap)[0],
                              read_converted(model, ids, mem, scores, M)[0], atol=1e-6)
        assert (read_converted(model, ids, mem, scores, 0, cap=cap)[0] - read_converted(model, ids, mem, scores, 0)[0]).abs().max() > 1e-5
