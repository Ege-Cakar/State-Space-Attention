"""Catch lost pretrained slot biases and a discontinuous soft-to-hard reader limit."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.ssa import SSAConfig, SSAModel
from needle_task.ssa_parallel import decide_random, forward_annealed, forward_parallel, replay


def case():
    torch.manual_seed(12)
    cfg = SSAConfig(vocab_size=17, n_layers=2, d_model=16, n_heads=4, d_ff=32,
                    dropout=0, chunk_size=2, mem_chunks=2, window_chunks=1)
    model = SSAModel(cfg).double()
    with torch.no_grad():
        model.seg.normal_(0, 0.4)
    ids = torch.randint(1, 17, (2, 19))
    mem = replay(2, 10, cfg, ids.device, decide_random())
    logw = torch.full((2, 10, 10), float('-inf'), dtype=torch.float64)
    for b in range(2):
        for t in range(10):
            live = mem.residents[b, t][mem.valid[t]]
            logw[b, t, live] = 0
            logw[b, t, max(0, t-1):t+1] = 0
    return model, ids, mem, logw


@pytest.mark.parametrize('checkpoint', [False, True])
def test_nonzero_bias_hard_limit_and_gradients(checkpoint):
    model, ids, mem, logw = case()
    params = [p for n, p in model.named_parameters() if not n.startswith('scorer.')]
    hard = forward_parallel(model, ids, mem, use_flex=False)
    gh = torch.autograd.grad(hard.square().sum(), params)
    soft = forward_annealed(model, ids, logw, membership=mem, grad_checkpoint=checkpoint)
    gs = torch.autograd.grad(soft.square().sum(), params)
    torch.testing.assert_close(soft, hard, atol=1e-10, rtol=1e-9)
    for a, b in zip(gs, gh):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-8)


def test_bias_survives_checkpoint_and_soft_restart(tmp_path):
    model, ids, mem, logw = case()
    logw = torch.zeros_like(logw)
    before = model.seg.detach().clone()
    path = tmp_path / 'pretrained.pt'
    torch.save(model.state_dict(), path)
    restored = copy.deepcopy(model)
    restored.load_state_dict(torch.load(path, weights_only=True))
    a = forward_annealed(model, ids, logw, membership=mem)
    b = forward_annealed(restored, ids, logw, membership=mem)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(restored.seg, before, atol=0, rtol=0)
    b.square().sum().backward()
    assert restored.seg.grad.abs().sum() > 0
    legacy = forward_annealed(model, ids, logw)
    assert not torch.allclose(a, legacy, atol=1e-10, rtol=1e-9)


def test_attention_teacher_reads_preserved_slot_biases(monkeypatch):
    from experiments.token_train import annealed_attention_mass
    model, ids, mem, logw = case()
    logw = torch.zeros_like(logw)
    mask = torch.zeros_like(ids, dtype=torch.bool); mask[:, -2:] = True
    probabilities = []
    original = torch.nn.functional.scaled_dot_product_attention
    def attention(q, k, v, **kwargs):
        probabilities.append((q @ k.transpose(-1, -2)/q.size(-1)**.5 + kwargs['attn_mask']).softmax(-1))
        return original(q, k, v, **kwargs)
    monkeypatch.setattr(torch.nn.functional, 'scaled_dot_product_attention', attention)
    actual = annealed_attention_mass(model, ids, mask, logw, membership=mem)
    rows = torch.tensor([ids.size(1)-3, ids.size(1)-2])
    expected = sum(p[:, :, rows].sum((1, 2)).view(2, 10, 2).sum(-1) for p in probabilities)
    expected[:, int(rows[0])//2:] = 0
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_low_precision_survival_keeps_fp32_clamp_and_finite_gradients(dtype):
    from experiments.token_train import anneal_logw
    model, _, mem, _ = case()
    scores = torch.linspace(-20, 20, mem.cands.numel()).reshape(mem.cands.shape).to(dtype).requires_grad_()
    reference = scores.detach().float().requires_grad_()
    actual = anneal_logw(scores, mem, model.cfg, 10, 1., .05)
    expected = anneal_logw(reference, mem, model.cfg, 10, 1., .05)
    assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward(); expected.sum().backward()
    assert torch.isfinite(scores.grad).all()
    torch.testing.assert_close(scores.grad, reference.grad.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize('soft', [False, True])
def test_ssa_bfloat16_autocast_reader_and_scorer_backward(soft):
    from needle_task.slm.models import make_model
    from test_slm_models import tiny
    cfg = tiny('ssa'); cfg['reader']['dropout'] = .1
    model = make_model(cfg).train()
    ids = torch.randint(1, cfg['reader']['vocab_size'], (4, 24))
    phase = dict(anneal=(.5, .1, 0., 1., None, False) if soft else None, ste_centered=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        logits = model(ids, attention_mask=torch.ones_like(ids, dtype=torch.bool), phase=phase, grad_checkpoint=True)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().flatten(0, 1), ids[:, 1:].flatten())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.scorer.parameters())
