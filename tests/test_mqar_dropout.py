"""Realistic Transformer dropout execution controls."""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from needle_task.mqar import generate_mqar
from needle_task.transformer import TransformerConfig, TransformerLM


@pytest.mark.parametrize('width,ff', [(512, 1376), (576, 1346)])
def test_realistic_dropout_eval_and_checkpoint_gradients(width, ff):
    torch.manual_seed(0)
    model = TransformerLM(TransformerConfig(8192, 512, 6, width, 8, ff, .1))
    assert model.drop.p == .1
    assert all(b.attn.drop.p == b.ffn.drop.p == .1 for b in model.blocks)
    x, targets, mask, _ = generate_mqar(8192, 1, 512, 64, 2)
    with sdpa_kernel(SDPBackend.MATH):
        model.eval()
        with torch.no_grad():
            rng = torch.get_rng_state()
            expected = model(x)
            assert torch.equal(expected, model(x)) and torch.equal(rng, torch.get_rng_state())
            control = TransformerLM(TransformerConfig(8192, 512, 6, width, 8, ff, 0.)).eval()
            control.load_state_dict(model.state_dict())
            assert torch.equal(expected, control(x))
            del control
        model.train()
        rng = torch.get_rng_state()
        plain = model(x)
        F.cross_entropy(plain[:, :-1][mask[:, 1:]], targets[:, 1:][mask[:, 1:]]).backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters()}
        after_rng = torch.get_rng_state()
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        checkpointed = model(x, grad_checkpoint=True)
        F.cross_entropy(checkpointed[:, :-1][mask[:, 1:]], targets[:, 1:][mask[:, 1:]]).backward()
        assert torch.equal(plain, checkpointed) and torch.equal(after_rng, torch.get_rng_state())
        assert all(torch.equal(grads[n], p.grad) for n, p in model.named_parameters())
        assert not torch.equal(plain, model(x))
