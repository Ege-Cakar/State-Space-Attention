"""Soft diagnostics preserve exact-match gates and the subsequent training state."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import token_train as tt
from needle_task.mqar import generate_mqar
from needle_task.ssa_semi import build_semi_model


def test_soft_metrics_use_separate_targets_and_global_token_counts(monkeypatch):
    # Uneven batches and answer counts distinguish query accuracy from example exact.
    logits = torch.zeros(3, 6, 8)
    targets = torch.zeros(3, 6, dtype=torch.long)
    mask = torch.zeros_like(targets, dtype=torch.bool)
    for row, positions in enumerate(([1], [1, 3, 5], [2, 4])):
        for pos in positions:
            targets[row, pos] = 7
            mask[row, pos] = True
            logits[row, pos - 1, 7 if (row, pos) != (1, 3) else 6] = 5
    inputs = torch.zeros_like(targets)
    inputs[:, 0] = torch.arange(3)  # Select canned logits without exposing answers.
    monkeypatch.setattr(tt, 'token_step', lambda m, s, ids, **kw: (logits[ids[:, 0]],))
    batches = [dict(input_ids=inputs[s], target_ids=targets[s], answer_mask=mask[s])
               for s in (slice(0, 2), slice(2, 3))]
    model = torch.nn.Identity()
    result = tt.evaluate_annealed(model, None, batches, 'cpu', None, return_metrics=True)
    assert result['val/soft_exact'] == 2 / 3
    assert result['val/soft_token_acc'] == 5 / 6
    losses = [F.cross_entropy(logits[s, :-1][mask[s, 1:]], targets[s, 1:][mask[s, 1:]])
              for s in (slice(0, 2), slice(2, 3))]
    assert result['val/soft_loss'] == sum(float(x) for x in losses) / 2
    assert tt.evaluate_annealed(model, None, batches, 'cpu', None) == result['val/soft_exact']
    assert model.training


@pytest.mark.parametrize('metrics', [False, True])
def test_empty_soft_loader(metrics):
    result = tt.evaluate_annealed(torch.nn.Identity(), None, [], 'cpu', None, return_metrics=metrics)
    assert result == (dict.fromkeys(('val/soft_exact', 'val/soft_token_acc', 'val/soft_loss'), 0.)
                      if metrics else 0.)


def test_scale20_soft_observer_preserves_rng_parameters_and_next_gradients():
    torch.manual_seed(0)
    model, scorer = build_semi_model(vocab_size=8192, pad_id=0, max_seq_len=512,
        n_layers=6, d_model=512, n_heads=8, d_ff=1376, dropout=0., chunk_size=8,
        mem_chunks=30, window_chunks=1, scorer_dim=320, scorer_layers=2)
    x, targets, mask, _ = generate_mqar(8192, 1, 512, 64, 2)
    batch = dict(input_ids=x, target_ids=targets, answer_mask=mask)
    anneal = (.4, .5, .01, 1., None, False)
    params = list(model.parameters()) + list(scorer.parameters())
    before = [p.detach().clone() for p in params]
    state = torch.get_rng_state()
    gradients = []
    with sdpa_kernel(SDPBackend.MATH):
        for metrics in (False, True):
            with torch.no_grad():
                for p, saved in zip(params, before):
                    p.copy_(saved)
                    p.grad = None
            torch.set_rng_state(state)
            result = tt.evaluate_annealed(model, scorer, [batch], 'cpu', anneal,
                                         return_metrics=metrics)
            assert torch.equal(torch.get_rng_state(), state)
            assert all(torch.equal(p, saved) for p, saved in zip(params, before))
            if not metrics:
                exact = result
            else:
                assert result['val/soft_exact'] == exact
            logits = tt.token_step(model, scorer, x, anneal=anneal, grad_checkpoint=True)[0]
            F.cross_entropy(logits[:, :-1][mask[:, 1:]], targets[:, 1:][mask[:, 1:]]).backward()
            gradients.append([None if p.grad is None else p.grad.clone() for p in params])
    for old, new in zip(*gradients):
        assert old is new if old is None or new is None else torch.equal(old, new)
