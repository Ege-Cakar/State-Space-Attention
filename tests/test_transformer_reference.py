"""Independent attention math and full-size causal/checkpoint controls for MQAR."""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from needle_task.mqar import generate_mqar
from needle_task.transformer import TransformerConfig, TransformerLM


def test_scale20_attention_against_complex_rotation_reference():
    torch.manual_seed(0)
    model = TransformerLM(TransformerConfig(8192, 512, 6, 512, 8, 1376, 0.))
    attn = model.blocks[0].attn.double()
    x = torch.randn(1, 512, 512, dtype=torch.float64, requires_grad=True)
    q, k, v = F.linear(x, attn.qkv.weight).reshape(1, 512, 3, 8, 64).unbind(2)
    # The constructor stores FP32 inverse frequencies; .double() promotes that buffer.
    freq = (10000. ** (-torch.arange(0, 64, 2).float() / 64)).double()
    phase = torch.arange(512, dtype=torch.float64)[:, None] * freq
    rotation = torch.polar(torch.ones_like(phase), phase)[None, :, None]

    def rotate(t):
        z = torch.complex(t[..., :32], t[..., 32:]) * rotation
        return torch.cat((z.real, z.imag), -1).transpose(1, 2)

    probs = (rotate(q) @ rotate(k).transpose(-1, -2) / 8).masked_fill(
        torch.ones(512, 512, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
    expected = F.linear((probs @ v.transpose(1, 2)).transpose(1, 2).reshape(1, 512, 512),
                        attn.out.weight)
    with sdpa_kernel(SDPBackend.MATH):
        actual = attn(x)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    grads = [torch.autograd.grad(y.square().sum(), [x, *attn.parameters()])
             for y in (actual, expected)]
    for actual, expected in zip(*grads):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


def test_scale20_checkpoint_gradients_and_causality_are_exact():
    torch.manual_seed(0)
    model = TransformerLM(TransformerConfig(8192, 512, 6, 512, 8, 1376, 0.))
    x, targets, mask, _ = generate_mqar(8192, 1, 512, 64, 2)
    with sdpa_kernel(SDPBackend.MATH):
        plain = model(x)
        F.cross_entropy(plain[:, :-1][mask[:, 1:]], targets[:, 1:][mask[:, 1:]]).backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        checkpointed = model(x, grad_checkpoint=True)
        F.cross_entropy(checkpointed[:, :-1][mask[:, 1:]], targets[:, 1:][mask[:, 1:]]).backward()
        assert torch.equal(plain, checkpointed)
        assert all(torch.equal(grads[n], p.grad) for n, p in model.named_parameters())
        with torch.no_grad():
            changed = x.clone()
            changed[:, 300:] = torch.randint(8192, changed[:, 300:].shape)
            assert torch.equal(plain[:, :300], model(changed)[:, :300])
