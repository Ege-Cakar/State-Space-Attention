"""DCP and DMS on the Transformer reader.

DCP has no official code: its pieces are checked against the paper's definitions (arXiv 2305.15805, Sec. 3):
the alpha-sigmoid as the argmax of p x + H_alpha(p), I as the explicit product, the step-function rule.
DMS pieces are checked against the authors' code (NVIDIA/Model-Optimizer@9dc9221 experimental/dms, run when
present at DMS_OFFICIAL, default .scratch/dms-official): gating, the training attention, the schedule.
Both models with gates that keep everything reproduce the plain Transformer."""
import ast
import math
import os
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.learned_eviction import (alpha_sigmoid, dcp_alpha, dcp_hard, dcp_soft, dms_hard, dms_soft,
                                          dms_straight_through, dms_target, penalty)
from needle_task.slm.models import make_model, parameter_count
from test_slm_models import tiny

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = Path(os.environ.get('DMS_OFFICIAL', ROOT/'.scratch/dms-official'))
official = pytest.mark.skipif(not (OFFICIAL/'dms/core.py').exists(), reason="authors' code not present")
DEFAULTS = dict(dcp=dict(rank=4, beta_init=2., alpha_max=8., alpha_updates=10, gamma=.3),
                dms=dict(window=3, tau=.1, logit_scale=100., logit_offset=5., final_cr=4., cr_updates=30))


def learned(method, **changes):
    cfg = tiny(); cfg['architecture'] = 'transformer_' + method
    cfg['eviction'] = dict(DEFAULTS[method], **changes)
    return cfg


def entropy(p, alpha):
    if alpha == 1:
        return -(p*p.log()).nan_to_num() - ((1-p)*(1-p).log()).nan_to_num()
    return (p - p**alpha + (1-p) - (1-p)**alpha) / (alpha*(alpha-1))


@pytest.mark.parametrize('alpha', [1., 1.3, 2., 4., 8.])
def test_alpha_sigmoid_is_the_entropy_argmax(alpha):
    x = torch.linspace(-3, 3, 121, dtype=torch.float64)
    grid = torch.linspace(0, 1, 200001, dtype=torch.float64)
    brute = grid[(grid[None]*x[:, None] + entropy(grid, alpha)[None]).argmax(1)]
    assert (alpha_sigmoid(x, alpha).double() - brute).abs().max() < 2e-5
    if alpha == 2:
        assert torch.allclose(alpha_sigmoid(x, 2.).double(), ((x+1)/2).clamp(0, 1), atol=1e-6)
    if alpha == 1:
        assert torch.allclose(alpha_sigmoid(x, 1.).double(), torch.sigmoid(x), atol=1e-7)


@pytest.mark.parametrize('alpha', [1., 1.5, 3., 8.])
def test_alpha_sigmoid_gradient_matches_finite_differences(alpha):
    edge = 1/(alpha-1) if alpha > 1 else 10.
    x = torch.linspace(-.9*edge, .9*edge, 41, dtype=torch.float64).clamp(-6, 6).requires_grad_()
    alpha_sigmoid(x, alpha).sum().backward()
    h = 1e-5                     # fp32 forward: difference noise ~6e-8/2h; slope reaches 32 at x = 0 for alpha = 8
    numeric = (alpha_sigmoid(x.detach()+h, alpha) - alpha_sigmoid(x.detach()-h, alpha)).double() / (2*h)
    assert torch.allclose(x.grad, numeric, rtol=2e-3, atol=5e-3)


def test_dcp_soft_is_the_product_definition_and_hard_is_the_step_rule():
    torch.manual_seed(0); L, alpha = 7, 3.
    x = torch.randn(2, L, L) * 2
    s = alpha_sigmoid(x, alpha)
    expected = torch.zeros(2, L, L)
    keep = torch.zeros(2, L, L, dtype=torch.bool)
    for k in range(L):
        for j in range(k+1):
            expected[:, k, j] = torch.prod(s[:, j+1:k+1, j], 1)
            keep[:, k, j] = (x[:, j+1:k+1, j] > 0).all(1)
    assert torch.allclose(dcp_soft(x, alpha).exp(), expected, atol=1e-6)
    assert torch.equal(dcp_hard(x), keep)
    far = x.sign() * (x.abs() + 1)        # every |x| >= 1/(alpha-1): saturated, soft keep is 1 or floored to ~0
    soft, hard = dcp_soft(far, 2.).exp(), dcp_hard(far)
    assert torch.equal(soft[hard], torch.ones(int(hard.sum()))) and soft[~hard].max() <= 1e-29


def test_schedules():
    e = DEFAULTS['dcp']
    assert dcp_alpha(e, 0) == 1 and dcp_alpha(e, 10) == 8 and dcp_alpha(e, 99) == 8
    assert math.isclose(dcp_alpha(e, 5), 4.5)
    d = DEFAULTS['dms']
    assert dms_target(d, 0) == 0 and math.isclose(dms_target(d, 30), .75) and math.isclose(dms_target(d, 300), .75)
    assert math.isclose(dms_target(d, 10), 1 - 1/2)


def test_dms_hard_rule():
    torch.manual_seed(1); L, w = 9, 2
    logits = torch.randn(1, 2, L)
    keep = torch.zeros(1, 2, L, L, dtype=torch.bool)
    for h in range(2):
        for q in range(L):
            for j in range(q+1):
                flagged = j+1 < L and logits[0, h, j+1] > 0
                keep[0, h, q, j] = q - j <= w or not flagged
    assert torch.equal(dms_hard(logits, w), keep)


def _shared(method, **changes):
    torch.manual_seed(2)
    base = make_model(tiny()); model = make_model(learned(method, **changes))
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing and all('.eviction.' in name for name in missing)
    return base, model


@pytest.mark.parametrize('method', ['dcp', 'dms'])
@pytest.mark.parametrize('training', [False, True])
def test_gates_that_keep_everything_reproduce_the_transformer(method, training):
    base, model = _shared(method)
    with torch.no_grad():
        for block in model.reader.blocks:
            if method == 'dcp':
                block.eviction.interaction_bias.fill_(1e4)
    if method == 'dms':
        model.reader.eviction['logit_offset'] = 1e4
    ids = torch.randint(0, 32, (2, 20)); mask = torch.ones_like(ids, dtype=torch.bool)
    base.train(training); model.train(training)
    assert torch.allclose(model(ids, attention_mask=mask), base(ids, attention_mask=mask), atol=1e-5)


@pytest.mark.parametrize('method', ['dcp', 'dms'])
def test_parameters_padding_statistics_and_gradients(method):
    base, model = _shared(method)
    assert parameter_count(learned(method))['total'] == sum(p.numel() for p in model.parameters())
    if method == 'dms':
        for block in model.reader.blocks:
            torch.nn.init.normal_(block.eviction.proj.weight, std=.05)
    torch.manual_seed(3); ids = torch.randint(0, 32, (1, 20)); model.train()
    padded = torch.cat([ids[:, :13], torch.zeros(1, 7, dtype=torch.long)], 1)
    mask = torch.arange(20)[None] < 13
    torch.manual_seed(4); full = model(ids[:, :13], attention_mask=torch.ones(1, 13, dtype=torch.bool))
    first = model.reader.eviction_stats['fraction']
    torch.manual_seed(4); out = model(padded, attention_mask=mask)
    if method == 'dcp':     # DMS noise is drawn for all 20 positions, so only DCP is deterministic across lengths
        assert torch.allclose(out[:, :13], full, atol=1e-5)
        assert torch.allclose(model.reader.eviction_stats['fraction'], first, atol=1e-6)
    terms, logged = penalty(model.reader, 5)
    (out[:, :13].logsumexp(-1).mean() + terms.sum()).backward()
    gates = [p for n, p in model.named_parameters() if '.eviction.' in n]
    assert gates and all(p.grad is not None and p.grad.abs().sum() > 0 for p in gates)
    model.eval()
    with torch.no_grad():
        model(padded, attention_mask=mask)
    assert model.reader.eviction_stats is None


def test_dcp_statistic_is_mean_keep_over_valid_pairs():
    _, model = _shared('dcp', alpha_updates=1)
    model.train(); model.reader.set_update(0)                 # alpha = 1
    ids = torch.randint(0, 32, (1, 11)); mask = torch.ones_like(ids, dtype=torch.bool)
    model(ids, attention_mask=mask)
    r = model.reader; x = r.drop(r.tok_emb(ids)); total = 0.
    for block in r.blocks:
        I = dcp_soft(block.eviction.logits(block.attn_norm(x)), 1.).exp()
        total += I[0].tril(-1).sum() / (11*10/2)
        x, _ = r._block(block, x, mask)
    assert torch.allclose(r.eviction_stats['fraction'], total[None] / 2, atol=1e-6)


def _source(path, name, replace=()):
    src = (OFFICIAL/path).read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    code = textwrap.dedent(ast.get_source_segment(src, node))
    for a, b in replace:
        assert a in code
        code = code.replace(a, b)
    return code


def _official(*specs, **namespace):
    ns = dict(torch=torch, **namespace)
    for spec in specs:
        exec(_source(*spec), ns)
    return ns


@official
def test_dms_gating_attention_and_schedule_equal_the_authors_code():
    from torch.nn.attention.flex_attention import flex_attention
    from types import SimpleNamespace
    ns = _official(('dms/core.py', 'get_gating_with_noise'),
                   # Eager flex attention on CPU (the compiled kernel is the same computation).
                   ('dms/attention.py', 'dms_attn_train_mode', (('torch.compile(flex_attention)', 'flex_attention'),)),
                   ('dms/training/engine.py', 'dms_schedule'),
                   flex_attention=flex_attention, MASK_VALUE=-50000.0, Any=object, TrainingArguments=object)
    torch.manual_seed(5); B, H, L, D, w, tau = 2, 3, 11, 8, 3, .1
    logits, noise = torch.randn(B, H, L), torch.randn(B, H, L)
    probs, decisions, z = ns['get_gating_with_noise'](logits, noise, tau)
    assert torch.equal(z, (logits+noise)/tau) and torch.equal(decisions, dms_straight_through(z))
    q, k, v = torch.randn(B, H, L, D), torch.randn(B, H, L, D), torch.randn(B, H, L, D)
    theirs = ns['dms_attn_train_mode'](q_flash=q.reshape(B*H, 1, L, D).transpose(1, 2), k=k, v=v, decision_logits=z,
                                       attention_mask=None, layer_idx=0, attn_scaling=1/math.sqrt(D), window_size=w)
    causal = torch.ones(L, L, dtype=torch.bool).tril()
    ours = F.scaled_dot_product_attention(q, k, v, attn_mask=dms_soft(z, w).masked_fill(~causal, float('-inf')))
    assert torch.allclose(theirs.reshape(B, H, L, D), ours, atol=1e-5)
    e = DEFAULTS['dms']
    for step in (0, 7, 30, 45):
        target, _ = ns['dms_schedule'](step, SimpleNamespace(max_steps=999), 1., e['final_cr'], e['cr_updates'])
        assert math.isclose(target, dms_target(e, step))


@official
def test_dms_loss_equals_the_authors_reduction():
    """modeling_qwen3_dms: per layer decisions[:, :, :-pad].mean((1, 2)), mean over layers, then
    clamp(target - fraction, 0).mean() over the batch."""
    src = (OFFICIAL/'models/qwen3/modeling_qwen3_dms.py').read_text()
    assert 'decisions[:, :, : -dms_state.right_padding_size]' in src and 'decisions.float().mean(dim=(1, 2))' in src
    assert 'torch.clamp(dms_state.target_frac_to_close - dms_frac_closed, min=0.0).mean()' in src
    _, model = _shared('dms')
    for block in model.reader.blocks:
        torch.nn.init.normal_(block.eviction.proj.weight, std=.05)
    model.train(); ids = torch.randint(0, 32, (2, 16)); mask = torch.arange(16)[None].expand(2, -1) < torch.tensor([[16], [10]])
    decisions = []
    import needle_task.learned_eviction as le    # capture each layer's hard decisions
    original = le.dms_straight_through
    le.dms_straight_through = lambda z: decisions.append(original(z)) or decisions[-1]
    try:
        model(ids, attention_mask=mask)
    finally:
        le.dms_straight_through = original
    theirs = torch.stack([torch.stack([d[b, :, :int(mask[b].sum())].float().mean() for b in range(2)])
                          for d in decisions]).mean(0)
    assert torch.allclose(model.reader.eviction_stats['fraction'], theirs, atol=1e-6)
    terms, _ = penalty(model.reader, 12)
    assert torch.allclose(terms.mean(), torch.clamp(dms_target(DEFAULTS['dms'], 12) - theirs, min=0).mean())
