"""Reader-only dropout: exact CPU controls, scorer isolation, and production-size B=1.

GPU kernels/performance and convergence require separate cluster evidence.
"""
from dataclasses import asdict
import sys

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.token_train import parse_args, token_step, validate_args
import experiments.token_train as tt
import parallel_train as pt
from needle_task.mqar import generate_mqar
from needle_task.ssa import ScorerMHA
from needle_task.ssa_parallel import (forward_annealed, forward_parallel, reader_eval,
                                      replay, decide_recency, solve_mask, training_pass)
from needle_task.ssa_semi import build_semi_model
from test_ssa_semi_factory import exact, small_cfg


def pair(dropout=.1, **kw):
    torch.manual_seed(2)
    return build_semi_model(**asdict(small_cfg(dropout=dropout, **kw)),
                            scorer_dim=16, scorer_layers=1)


def read(model, ids, kind, checkpoint=False, **kw):
    t = (ids.size(1) + model.cfg.chunk_size - 1) // model.cfg.chunk_size
    if kind == 'soft':
        logw = torch.zeros(ids.size(0), t, t, requires_grad=True)
        return forward_annealed(model, ids, logw, grad_checkpoint=checkpoint, **kw), logw
    mem = replay(ids.size(0), t, model.cfg, ids.device, decide_recency(model.cfg.chunk_size))
    weight = None if kind == 'plain' else torch.ones(ids.size(0), t, model.cfg.mem_chunks, requires_grad=True)
    out = forward_parallel(model, ids, mem, ste_w=weight, ste_centered=kind == 'centered',
                           grad_checkpoint=checkpoint, **kw)
    return out, weight


def grads(model):
    return {n: None if p.grad is None else p.grad.detach().clone() for n, p in model.named_parameters()}


@pytest.mark.parametrize('kind', ['plain', 'exact', 'centered', 'soft'])
@pytest.mark.parametrize('length', [3, 13, 37])  # no eviction, eviction, and chunk padding
def test_eval_and_checkpoint_rng_gradients(kind, length):
    model, _ = pair()
    ids = torch.arange(length)[None] % 42 + 1
    control, _ = pair(0.)
    exact(model.state_dict(), control.state_dict())
    with sdpa_kernel(SDPBackend.MATH):
        model.eval(); control.eval()
        with torch.no_grad():
            rng = torch.get_rng_state()
            out, _ = read(model, ids, kind)
            exact(out, read(control, ids, kind)[0])
            exact(rng, torch.get_rng_state())
        model.train()
        rng = torch.get_rng_state()
        out, weights = read(model, ids, kind)
        out.square().mean().backward()
        expected = grads(model)
        wg = None if weights is None else weights.grad.clone()
        after = torch.get_rng_state()
        assert not torch.equal(rng, after)
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        actual, weights = read(model, ids, kind, checkpoint=True)
        actual.square().mean().backward()
        exact(out, actual); exact(expected, grads(model)); exact(after, torch.get_rng_state())
        exact(wg, None if weights is None else weights.grad)
        assert not torch.equal(out, read(model, ids, kind)[0])


@pytest.mark.parametrize('mode,anneal', [('original', None), ('reindex', None),
                                       ('original', (0.5, 1., 0., 1., None, False))])
def test_raw_embeddings_and_scorer_are_unchanged(mode, anneal):
    model, scorer = pair(position_mode=mode)
    after_init = torch.get_rng_state()
    baseline, baseline_scorer = pair(0., position_mode=mode)
    exact(after_init, torch.get_rng_state())
    exact(model.state_dict(), baseline.state_dict()); exact(scorer.state_dict(), baseline_scorer.state_dict())
    assert model.drop.p == .1 and all(b.ffn.drop.p == .1 for b in model.blocks)
    assert all(m.p == 0 for m in scorer.modules() if isinstance(m, (torch.nn.Dropout, ScorerMHA)))
    ids = torch.arange(36)[None] % 42 + 1
    first = token_step(model, scorer, ids, want_h=True, return_scores=True, anneal=anneal)
    second = token_step(model, scorer, ids, want_h=True, return_scores=True, anneal=anneal)
    reference = token_step(baseline, baseline_scorer, ids, want_h=True, return_scores=True, anneal=anneal)
    assert not torch.equal(first[0], second[0])
    for out in (second, reference):
        exact(first[1:5], out[1:5])  # membership, probabilities, IDs, and differentiable scores
    raw = model.tok(ids).view_as(first[-2])
    exact(raw, first[-2]); exact(raw, second[-2])
    first[0].square().mean().backward()
    assert model.tok.weight.grad.abs().sum() > 0
    assert sum(p.grad.abs().sum() for p in scorer.parameters() if p.grad is not None) > 0


@pytest.mark.parametrize('centered', [False, True])
def test_attention_dropout_is_after_ste_normalization(monkeypatch, centered):
    # A fixed mask that drops alternate whole query rows makes an independent output reference
    # possible. Renormalizing AFTER dropout would incorrectly cancel the surviving rows' factor 2.
    model, _ = pair(n_layers=1)
    ids = torch.arange(36)[None] % 42 + 1
    factor = (torch.arange(36).remainder(2) * 2).view(1, 36, 1)
    seen = []
    def attention_mask(x, p=0.5, training=True, inplace=False):
        if x.ndim == 5:
            seen.append(x.detach())
            return x * factor.view(1, 9, 1, 4, 1)
        return x  # isolate attention probability dropout from embedding and FFN dropout
    monkeypatch.setattr(F, 'dropout', attention_mask)
    kind = 'centered' if centered else 'exact'
    actual, w = read(model, ids, kind)
    actual.square().sum().backward()
    expected_grad, wg = grads(model), w.grad.clone()
    assert len(seen) == 1
    torch.testing.assert_close(seen[0].sum(-1), torch.ones_like(seen[0].sum(-1)))
    model.zero_grad(set_to_none=True)
    monkeypatch.setattr(F, 'dropout', lambda x, *a, **kw: x)
    hook = model.blocks[0].attn.out.register_forward_pre_hook(lambda m, a: (a[0] * factor,))
    reference, w = read(model, ids, kind)
    reference.square().sum().backward()
    hook.remove()
    exact(actual, reference); exact(expected_grad, grads(model)); exact(wg, w.grad)


def test_sdpa_dropout_arguments_and_explicit_flex_rejection(monkeypatch):
    model, _ = pair()
    ids = torch.arange(36)[None] % 42 + 1
    sdpa, probabilities = F.scaled_dot_product_attention, []
    def capture(*a, **kw):
        probabilities.append(kw.get('dropout_p', 0.0))
        return sdpa(*a, **kw)
    monkeypatch.setattr(F, 'scaled_dot_product_attention', capture)
    for training in (True, False):
        model.train(training)
        for kind in ('plain', 'soft'):
            probabilities.clear()
            read(model, ids, kind)
            assert probabilities == [(.1 if training else 0.)] * model.cfg.n_layers
    model.train()
    with pytest.raises(ValueError, match='does not support training with attention dropout'):
        read(model, ids, 'plain', use_flex=True)


@pytest.mark.parametrize('kind', ['plain', 'exact', 'centered', 'soft'])
def test_dropout_preserves_causality_and_supplied_embeddings(kind):
    model, _ = pair()
    ids = torch.arange(36)[None] % 42 + 1
    embeddings = model.tok(ids).detach().requires_grad_()
    original = embeddings.detach().clone()
    rng = torch.get_rng_state()
    before, _ = read(model, ids, kind, embeddings=embeddings)
    before[:, :23].square().sum().backward()
    assert embeddings.grad[:, 23:].count_nonzero() == 0
    assert embeddings.grad[:, :23].count_nonzero() > 0
    exact(original, embeddings.detach())
    changed = original.clone(); changed[:, 23:] += 1
    torch.set_rng_state(rng)
    after, _ = read(model, ids, kind, embeddings=changed)
    exact(before[:, :23], after[:, :23])


def test_dropout_argument_validation(monkeypatch):
    for value in ('-0.1', '1', 'nan', 'inf'):
        monkeypatch.setattr(sys, 'argv', ['token_train', '--dropout', value])
        with pytest.raises(ValueError, match='--dropout must be'):
            validate_args(parse_args())
    monkeypatch.setattr(sys, 'argv', ['token_train', '--dropout', '.1', '--scorer-mode', 'parallel'])
    with pytest.raises(ValueError, match='default --scorer-mode semi'):
        validate_args(parse_args())


def test_reader_eval_restores_mixed_modes_even_after_error():
    model, scorer = pair()
    model.blocks[0].ffn.eval()
    modes = [m.training for m in model.modules()]
    with pytest.raises(RuntimeError, match='test restoration'):
        with reader_eval(model):
            assert torch.is_grad_enabled() and scorer.training
            assert not any(m.training for m in model.modules())
            with reader_eval(model):
                assert not model.training
            raise RuntimeError('test restoration')
    assert modes == [m.training for m in model.modules()]


@pytest.mark.parametrize('length', [4, 13])
def test_measurement_without_evictions_is_dropout_free(length):
    model, scorer = pair(mem_chunks=30)
    ids = torch.arange(length)[None] % 42 + 1
    rng = torch.get_rng_state()
    out = token_step(model, scorer, ids, backbone_grad=False, want_h=True)
    assert out[1].E == 0 and model.training
    exact(rng, torch.get_rng_state())
    with reader_eval(model):
        control = token_step(model, scorer, ids, backbone_grad=False, want_h=True)
    exact(out, control)


def recovery_args(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['token_train', '--dropout', '.1', '--accept-alpha', '0',
        '--recovery-accept', '1', '--recovery-trigger', '-100', '--recovery-frac', '1',
        '--recovery-max', '2', '--accept-max-passing', '0', '--search-rows', '4',
        '--credit-advantage', 'relative', '--trigger-mode', 'rank', '--quest-shadow', '--quest-topk', '2'])
    return parse_args()


def test_recovery_baseline_candidates_credit_and_gradients(monkeypatch):
    model, scorer = pair()
    ids = torch.arange(72).view(2, 36) % 42 + 1
    targets = ids.roll(3, 1)
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -4:] = True
    args = recovery_args(monkeypatch)
    results = []
    with sdpa_kernel(SDPBackend.MATH):
        for training, seed in ((False, 5), (True, 1000)):
            model.train(training); model.zero_grad(set_to_none=True); scorer.zero_grad(set_to_none=True)
            torch.manual_seed(seed); rng = torch.get_rng_state()
            logits, mem, sd, si, scores = token_step(model, scorer, ids, backbone_grad=False, return_scores=True)
            assert not logits.requires_grad and scores.requires_grad
            base = pt.per_example_answer_loss(logits, targets, amask)
            # A stochastic LM baseline must be ignored and recomputed, including credit weights.
            supplied = base + 100 if training else base
            events = {}
            out = pt.recovery_credit(model, ids, amask, supplied, sd, si, 4, args,
                                      ids.device, mem, events=events, sel_scores=scores, target_ids=targets)
            assert out[2] > 0, 'Exercise an accepted event, not only the empty-credit path'
            out[0].backward()
            assert scorer.head.weight.grad.abs().sum() > 0 and model.tok.weight.grad.abs().sum() > 0
            exact(rng, torch.get_rng_state())
            assert model.training == training
            results.append((logits, out, events, grads(model), grads(scorer)))
        exact(*results)


def test_deferred_flush_anchors_and_quest_reads_have_no_dropout(monkeypatch):
    model, scorer = pair()
    ids = torch.arange(72).view(2, 36) % 42 + 1
    targets = ids.roll(3, 1)
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -8:] = True
    args = recovery_args(monkeypatch)
    captured, original = [], tt.recovery_credit
    def credit(*a, **kw):
        assert not model.training
        captured.append((a[2].clone(), a[3].clone(), kw['anchors'].clone()))
        return original(*a, **kw)
    monkeypatch.setattr(tt, 'recovery_credit', credit)
    results = []
    with sdpa_kernel(SDPBackend.MATH):
        for seed in (2, 333):
            model.zero_grad(set_to_none=True); scorer.zero_grad(set_to_none=True)
            torch.manual_seed(seed); rng = torch.get_rng_state()
            buf = [tt.recovery_item(ids, amask, [[], []], target_ids=targets)]
            quest = {k: [] for k in ('top1', 'auc', 'exact_auc', 'trig')}
            out = tt.flush_recovery(model, scorer, buf, args, 4, ids.device, 2, quest_acc=quest)
            assert not buf and model.training and scorer.training
            exact(rng, torch.get_rng_state())
            results.append((out, quest))
        exact(*captured); exact(*results)


def test_legacy_hidden_paths_keep_zero_dropout_guard():
    model, _ = pair()
    ids = torch.arange(36)[None] % 42 + 1
    mem = replay(1, 9, model.cfg, ids.device, decide_recency(4))
    with pytest.raises(AssertionError, match='requires dropout=0'):
        solve_mask(model, ids, 'conv')
    with pytest.raises(AssertionError, match='requires dropout=0'):
        training_pass(model, ids, mem)


@pytest.mark.parametrize('kind', ['soft', 'centered'])
def test_realistic_reader_dropout(kind):
    # Exact current MQAR parameter shapes; one example, no full dataset allocation.
    torch.manual_seed(0)
    model, scorer = build_semi_model(vocab_size=8192, n_layers=6, d_model=512, n_heads=8,
        d_ff=1376, chunk_size=8, mem_chunks=30, window_chunks=1, dropout=.1,
        scorer_dim=320, scorer_layers=2, max_seq_len=512)
    assert sum(p.numel() for net in (model, scorer) for p in net.parameters()) == 26644352
    ids, targets, mask, _ = generate_mqar(8192, 1, 512, 64, 2)
    anneal = (0.5, 1., 0., 1., None, False) if kind == 'soft' else None
    with sdpa_kernel(SDPBackend.MATH):
        rng = torch.get_rng_state()
        expected = token_step(model, scorer, ids, ste_centered=True, anneal=anneal)
        F.cross_entropy(expected[0][:, :-1][mask[:, 1:]], targets[:, 1:][mask[:, 1:]]).backward()
        gs, ss, after = grads(model), grads(scorer), torch.get_rng_state()
        model.zero_grad(set_to_none=True); scorer.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        actual = token_step(model, scorer, ids, ste_centered=True, anneal=anneal, grad_checkpoint=True)
        F.cross_entropy(actual[0][:, :-1][mask[:, 1:]], targets[:, 1:][mask[:, 1:]]).backward()
        exact(expected, actual); exact(gs, grads(model)); exact(ss, grads(scorer))
        exact(after, torch.get_rng_state())
        assert all(torch.isfinite(g).all() for g in gs.values() if g is not None)
        assert sum(g.abs().sum() for g in ss.values() if g is not None) > 0
