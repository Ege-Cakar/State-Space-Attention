"""Bounded flushes retain the whole bank's relative-credit objective."""
from argparse import Namespace
from contextlib import nullcontext
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.token_train import parse_args, recovery_item
from experiments.parallel_train import counterfactual_credit
from needle_task.slm import recovery as module
from needle_task.slm.models import make_model
from test_slm_models import tiny


def fixture():
    model = nn.Module()
    model.reader = nn.Linear(3, 1, bias=False, dtype=torch.float64)
    model.reader.cfg = SimpleNamespace(chunk_size=2)
    model.scorer = nn.Embedding(4, 3, dtype=torch.float64)
    model.unused = nn.Parameter(torch.tensor(2., dtype=torch.float64))
    with torch.no_grad():
        model.reader.weight.copy_(torch.tensor([[.2, -.1, .3]]))
        model.scorer.weight.copy_(torch.tensor([[.4, .7, -.2], [.1, -.3, .8],
                                              [.6, -.5, .3], [-.2, .1, .5]]))
    model.reader.weight.grad = torch.full_like(model.reader.weight, 2.)
    model.unused.grad = torch.tensor(3., dtype=torch.float64)
    ids = torch.tensor([[0, 7, 8], [1, 9, 10], [2, 11, 12], [3, 13, 14]])
    bank = [recovery_item(ids[:3], torch.ones_like(ids[:3], dtype=torch.bool), [[], [], []]),
            recovery_item(ids[3:, :2], torch.ones_like(ids[3:, :2], dtype=torch.bool), [[]],
                          target_ids=ids[3:, :2]+1)]
    args = Namespace(credit_advantage='relative', rank_weight=0., recovery_weight=7.,
                     credit_step='rerun', credit_occ_norm=False, ste_temp=1., quest_shadow=False)
    return model, bank, args


def controlled_flush(reader, scorer, buf, args, C, device, norm_n, **kwargs):
    """Replace the expensive search; retain the real counterfactual-credit estimator."""
    rows = torch.cat([item[0][:, 0] for item in buf]); buf.clear()
    scores = (scorer(rows) + reader.weight).unsqueeze(0)
    ids = torch.tensor([0, 2, 4]).expand(1, len(rows), 3)
    mem = SimpleNamespace(decisions=torch.full((len(rows), 1), 2))
    losses = {0: [(0, .9)], 1: [(0, .1), (2, .55)], 2: [(0, 1.)], 3: []}
    accepted = [(b, c, best) for b, row in enumerate(rows.tolist()) for c, best in losses[row]]
    events = {}
    loss = counterfactual_credit(scores.neg().softmax(-1), ids, scores, mem, accepted,
                                 torch.ones(len(rows)), C, args, events)/norm_n
    hm = dict(events['credit_diag'], searched=2*len(rows))
    count = hm['accepted_rows']; zero = loss.new_zeros(())
    return loss, zero, zero, 0, count, .5*count, 0, len(rows), len(rows), zero, hm


@pytest.mark.parametrize('mode', ['relative', 'uniform'])
@pytest.mark.parametrize('micro_batch_size', [1, 2, 3])
def test_bounded_gradient_matches_global_credit(mode, micro_batch_size, monkeypatch):
    # Independently normalized minibatches misweight .1 versus .9 advantages.
    model, bank, args = fixture(); args.credit_advantage = mode
    reference = copy.deepcopy(model)
    for p, q in zip(model.parameters(), reference.parameters()):
        q.grad = None if p.grad is None else p.grad.clone()
    expected = controlled_flush(reference.reader, reference.scorer, list(bank), args, 2,
                                torch.device('cpu'), norm_n=12)
    (args.recovery_weight*expected[0]).backward()
    sizes = []
    def bounded_flush(reader, scorer, batch, *a, **kw):
        sizes.append(sum(item[0].size(0) for item in batch))
        return controlled_flush(reader, scorer, batch, *a, **kw)
    monkeypatch.setattr(module, 'flush_recovery', bounded_flush)
    progress = []
    result = module.bounded_recovery(model, bank, args, torch.device('cpu'), norm_n=12,
        sample_temp=0., micro_batch_size=micro_batch_size, autocast=nullcontext,
        progress_callback=lambda: progress.append(True))
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-12, atol=1e-12)
    assert not bank and len(progress) == (4+micro_batch_size-1)//micro_batch_size
    assert max(sizes) <= micro_batch_size and sum(sizes) == 4
    assert result['recovered'] == 3 and result['buffered'] == 4 and result['searched'] == 8
    assert result['accepted_rows'] == 3 and result['advantage_sum'] == pytest.approx(1.)


@pytest.mark.parametrize('row', [2, 3])
def test_zero_credit_preserves_existing_gradients(row, monkeypatch):
    model, _, args = fixture()
    ids = torch.tensor([[row, 7]])
    bank = [recovery_item(ids, ids.bool(), [[]])]
    main = [p.grad for p in model.parameters()]
    values = [None if grad is None else grad.clone() for grad in main]
    monkeypatch.setattr(module, 'flush_recovery', controlled_flush)
    result = module.bounded_recovery(model, bank, args, torch.device('cpu'), norm_n=5,
        sample_temp=0., micro_batch_size=1, autocast=nullcontext)
    for p, grad, value in zip(model.parameters(), main, values):
        if grad is not None:
            torch.testing.assert_close(p.grad, value, rtol=0, atol=0)
            torch.testing.assert_close(grad, value, rtol=0, atol=0)
        elif p.grad is not None:
            assert not p.grad.count_nonzero()
    assert result['recovered'] == int(row == 2) and not bank


@pytest.mark.parametrize('fail_at', ['search', 'backward', 'progress'])
def test_failure_restores_main_gradients_and_bank(fail_at, monkeypatch):
    model, bank, args = fixture(); originals = list(bank)
    main = [p.grad for p in model.parameters()]
    values = [None if grad is None else grad.clone() for grad in main]
    calls = 0
    def fail(*a, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('interrupted recovery')
        return controlled_flush(*a, **kw)
    def progress():
        raise RuntimeError('interrupted recovery')
    if fail_at == 'backward':
        model.scorer.weight.register_hook(lambda _: progress())
    monkeypatch.setattr(module, 'flush_recovery', fail if fail_at == 'search' else controlled_flush)
    with pytest.raises(RuntimeError, match='interrupted recovery'):
        module.bounded_recovery(model, bank, args, torch.device('cpu'), norm_n=12,
            sample_temp=0., micro_batch_size=1, autocast=nullcontext,
            progress_callback=progress if fail_at == 'progress' else None)
    assert len(bank) == len(originals) and all(a is b for a, b in zip(bank, originals))
    for p, grad, value in zip(model.parameters(), main, values):
        assert p.grad is grad
        if grad is not None:
            torch.testing.assert_close(p.grad, value, rtol=0, atol=0)


def test_rank_weight_is_rejected_before_consuming_bank():
    model, bank, args = fixture(); args.rank_weight = .1
    main = [p.grad for p in model.parameters()]
    with pytest.raises(ValueError, match='rank_weight'):
        module.bounded_recovery(model, bank, args, 'cpu', norm_n=12,
            sample_temp=0., micro_batch_size=1, autocast=nullcontext)
    assert len(bank) == 2 and all(p.grad is grad for p, grad in zip(model.parameters(), main))


def test_real_tiny_ssa_flush():
    torch.manual_seed(3)
    model = make_model(tiny('ssa'))
    ids = torch.randint(1, 32, (3, 16))
    bank = [recovery_item(ids, torch.ones_like(ids, dtype=torch.bool), [[], [], []],
                          target_ids=(ids+1)%32)]
    args = parse_args([])
    args.search_rows = 2; args.recovery_accept = 1.; args.recovery_weight = 1.
    args.quest_shadow = True; args.quest_topk = 1
    result = module.bounded_recovery(model, bank, args, torch.device('cpu'), norm_n=3,
        sample_temp=0., micro_batch_size=1, autocast=nullcontext)
    assert not bank and result['buffered'] == 3 and result['searched'] > 0
    assert result['recovered'] > 0
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    assert any(grad.count_nonzero() for grad in grads)
