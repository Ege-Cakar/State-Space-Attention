"""CPU tests of precision boundaries; these do not execute native CUDA kernels."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from needle_task.slm.thesis_native_precision import (
    _install_boundaries, install_native_precision, validate_optimizer_precision,
)


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Linear(4, 1)
        self.seen = None

    def forward(self, k, v):
        self.seen = (k.dtype, v.dtype, torch.is_autocast_enabled('cpu'))
        score = self.score(k + v)
        return score, score > 0, k, v


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(4, 4)
        self.router = Router()
        self.out = nn.Linear(4, 4)
        self.mlp = nn.Linear(4, 4)
        self.seen = None

    def forward(self, x, *, fail=False):
        if fail:
            raise RuntimeError('intentional failure')
        q = self.q(x)
        score, selected, k, v = self.router(q, q)
        self.seen = (q.dtype, score.dtype, selected.dtype, k.dtype, v.dtype)
        return x + self.out(v * score.to(v.dtype)) + self.mlp(x)


def install(reader):
    return _install_boundaries(reader, projections=[('q', reader.q)],
        outputs=[('out', reader.out)], routers=[('router', reader.router)],
        device_type='cpu', manifest={'policy': 'cpu_boundary_test'})


def test_selective_dispatch_preserves_fp32_parameters_residuals_and_router():
    reader = Reader(); x = torch.randn(2, 4, requires_grad=True)
    original = {n: p.detach().clone() for n, p in reader.named_parameters()}
    keys = tuple(reader.state_dict()); policy = install(reader)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        y = reader(x)
        assert torch.is_autocast_enabled('cpu')
    assert y.dtype == torch.float32
    assert reader.seen == (torch.bfloat16, torch.float32, torch.bool, torch.bfloat16, torch.bfloat16)
    assert reader.router.seen == (torch.float32, torch.float32, False)
    assert tuple(reader.state_dict()) == keys
    for name, p in reader.named_parameters():
        assert p.dtype == torch.float32
        torch.testing.assert_close(p, original[name], rtol=0, atol=0)
    loss = y.square().mean(); loss.backward()
    assert loss.dtype == torch.float32 and x.grad.dtype == torch.float32
    assert all(p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()
               for p in reader.parameters())
    optimizer = torch.optim.AdamW(reader.parameters(), lr=.001)
    optimizer.step(); validate_optimizer_precision(optimizer)
    assert policy.manifest == {'policy': 'cpu_boundary_test'}


def test_boundary_equation_and_gradients_match_explicit_cast_reference():
    torch.manual_seed(4); reader = Reader(); reference = Reader()
    reference.load_state_dict(reader.state_dict()); install(reader)
    x = torch.randn(3, 4); actual = reader(x)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        q = reference.q(x)
    score, _, _, v = reference.router(q.float(), q.float())
    expected = x + reference.out((v.to(torch.bfloat16) * score.to(torch.bfloat16)).float()) + reference.mlp(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward(); expected.sum().backward()
    for a, b in zip(reader.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_exception_restores_autocast_and_remove_restores_original_forward():
    reader = Reader(); x = torch.randn(2, 4); expected = reader(x); policy = install(reader)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match='intentional'):
            reader(x, fail=True)
        assert torch.is_autocast_enabled('cpu')
    policy.remove()
    torch.testing.assert_close(reader(x), expected, rtol=0, atol=0)
    assert not hasattr(reader, '_ssa_native_precision')
    policy.remove()  # idempotent cleanup


def test_rejects_duplicate_policy_preexisting_forward_and_parameter_casts():
    reader = Reader(); policy = install(reader)
    with pytest.raises(ValueError, match='already'):
        install(reader)
    reader.to(torch.bfloat16)
    with pytest.raises(ValueError, match='FP32'):
        reader(torch.ones(1, 4))
    policy.remove()
    reader = Reader(); reader.q.forward = lambda x: x
    with pytest.raises(ValueError, match='forward'):
        install(reader)
    assert not hasattr(reader, '_ssa_native_precision')


def test_optimizer_rejects_reduced_state_or_weights():
    p = nn.Parameter(torch.ones(2)); opt = torch.optim.AdamW([p], lr=.001)
    p.sum().backward(); opt.step(); validate_optimizer_precision(opt)
    opt.state[p]['exp_avg'] = opt.state[p]['exp_avg'].bfloat16()
    with pytest.raises(ValueError, match='optimizer state'):
        validate_optimizer_precision(opt)
    opt = torch.optim.SGD([nn.Parameter(torch.ones(2, dtype=torch.bfloat16))], lr=.1)
    with pytest.raises(ValueError, match='parameters'):
        validate_optimizer_precision(opt)


def test_public_installer_rejects_unknown_backend_and_non_native_reader(tmp_path):
    with pytest.raises(ValueError, match='backend'):
        install_native_precision(Reader(), source_root=tmp_path, backend='other')
    with pytest.raises((ValueError, RuntimeError), match='native|pinned|checkout'):
        install_native_precision(Reader(), source_root=tmp_path, backend='hola')


def test_checkpoint_recomputation_retains_precision_boundaries():
    from torch.utils.checkpoint import checkpoint
    reader = Reader(); install(reader)
    x = torch.randn(2, 4, requires_grad=True)
    y = checkpoint(reader, x, use_reentrant=False)
    y.square().sum().backward()
    assert y.dtype == torch.float32 and torch.isfinite(x.grad).all()
    assert all(p.grad.dtype == torch.float32 for p in reader.parameters())


def test_rejects_float_mask_that_would_promote_lalte_qkv_to_fp32():
    reader = Reader(); install(reader)
    with pytest.raises(ValueError, match='attention_mask'):
        reader(torch.randn(2, 4), attention_mask=torch.ones(2, 4))


def test_deepcopy_rejects_bound_reader_but_state_dict_copy_is_safe():
    import copy
    reader = Reader(); install(reader)
    with pytest.raises(TypeError, match='state_dict'):
        copy.deepcopy(reader)
    state = copy.deepcopy(reader.state_dict())
    assert state.keys() == reader.state_dict().keys()


def test_only_canonical_hola_surprise_cache_is_accepted():
    from needle_task.slm.thesis_native_precision import _canonical_hola_cache
    mixer = SimpleNamespace(use_gdn_swa=True, gdn_swa_evict='betae',
        gdn_swa_cache_norm='rms', gdn_swa_cache_kernel='sdpa',
        swa_tau=nn.Parameter(torch.ones(2), requires_grad=False))
    assert _canonical_hola_cache(mixer)
    mixer.gdn_swa_evict = 'recency'
    assert not _canonical_hola_cache(mixer)
    mixer.gdn_swa_evict = 'betae'; mixer.swa_tau.requires_grad_(True)
    assert not _canonical_hola_cache(mixer)
