"""Fixed answer weighting: gradient isolation, unchanged warmup/defaults, and exact resume."""
import shlex
import sys
from types import SimpleNamespace

import pytest
import torch

from test_scale20_task_dropout import stories
from test_training_compatibility import COMMON, ROOT, TOKEN, exact, run, scientific_state
from experiments.grpo_train import per_example_answer_loss
from needle_task.train import (causal_answer_loss, causal_text_loss, load_torch, validate_vt_answer_weight,
                               vt_answer_weight, vt_training_loss)

load_torch()


@pytest.mark.parametrize('answer_loss', [causal_answer_loss, per_example_answer_loss])
@pytest.mark.parametrize('weight', [1., 2., 4.])
def test_gradient_isolation(answer_loss, weight):
    torch.manual_seed(9)
    logits = torch.randn(2, 9, 11, dtype=torch.float64, requires_grad=True)
    ids = torch.randint(1, 11, (2, 9)); ids[1, -2:] = 0
    mask = torch.zeros_like(ids, dtype=torch.bool); mask[0, 3:6] = True; mask[1, 4] = True
    raw = answer_loss(logits, ids, mask)
    original = raw.detach().clone()
    text = causal_text_loss(logits, ids, mask, 0)
    ga = torch.autograd.grad(raw.mean(), logits, retain_graph=True)[0]
    gt = torch.autograd.grad(text, logits, retain_graph=True)[0]
    loss = vt_training_loss(raw.mean(), logits, ids, mask, 0, 1., weight)
    g = torch.autograd.grad(loss, logits)[0]
    torch.testing.assert_close(g, weight * ga + gt, rtol=1e-14, atol=1e-14)
    exact(raw.detach(), original)  # The per-example recovery baseline is not mutated.
    assert torch.equal(g[1, -3:], torch.zeros_like(g[1, -3:]))


def test_default_identity_and_language_warmup():
    loss = torch.tensor(2., requires_grad=True)
    assert vt_training_loss(loss, None, None, None, 0, 0, 1) is loss
    args = SimpleNamespace(vt_answer_weight=4.)
    assert vt_answer_weight(args, 'lm_text') == 1
    for task in ('lm_vt', 'ruler_vt'):
        assert vt_answer_weight(args, task) == 4


@pytest.mark.parametrize('weight', [0., -1., float('nan'), float('inf'), -float('inf')])
def test_invalid_weight(weight):
    with pytest.raises(ValueError, match='finite and positive'):
        validate_vt_answer_weight(SimpleNamespace(vt_answer_weight=weight, task='lm_vt'))


def test_resume_contract():
    args = SimpleNamespace(vt_answer_weight=1., task='lm_vt')
    validate_vt_answer_weight(args, {'args': {}})  # Old checkpoint means 1x.
    args.vt_answer_weight = 2.
    with pytest.raises(ValueError, match='resume checkpoint'):
        validate_vt_answer_weight(args, {'args': {}})
    validate_vt_answer_weight(args, {'args': {'vt_answer_weight': 2.}})
    args.task = 'lm_text'
    with pytest.raises(ValueError, match='requires lm_vt or ruler_vt'):
        validate_vt_answer_weight(args)


def recipe(tmp_path, arm):
    path = shlex.quote(str(stories(tmp_path/'stories.txt')))
    task = (f'--task lm_vt --text-path {path} --context-length 256 --max-seq-len 512 '
            '--num-pairs 4 --num-triggered 2 --key-length 3 --value-length 2 '
            '--chain-length 1 --alias-query name --vt-lm-loss 1 --lm-split-docs '
            '--lm-samples 0 --fresh-data --curriculum --stage-max-epochs 1 '
            '--language-stage-epochs 1 --val-examples 4 --chunk-size 8 --mem-chunks 14')
    extra = '--dropout .1 --grad-checkpoint'
    if arm == 'ssa':
        extra += (' --anneal-frac .75 --anneal-soft-eval --anneal-distill-weight 1 '
                  '--quest-shadow --quest-topk 2 --trigger-mode rank --accept-alpha 0')
    return TOKEN if arm == 'ssa' else ['-m', 'needle_task.train', '--no-progress'], task, extra


@pytest.mark.parametrize('arm', ['ssa', 'transformer'])
@pytest.mark.parametrize('weight', [2, 4])
def test_weighted_warmup_and_resume(tmp_path, arm, weight):
    prefix, task, extra = recipe(tmp_path, arm)
    baseline = run(ROOT, prefix, task, extra, tmp_path/'baseline', stop=2)
    weighted = extra+f' --vt-answer-weight {weight}'
    partial = run(ROOT, prefix, task, weighted, tmp_path/'resume', stop=2)
    exact(scientific_state(baseline), scientific_state(partial))
    full = run(ROOT, prefix, task, weighted, tmp_path/'full', stop=4)
    resumed = run(ROOT, prefix, task, weighted, tmp_path/'resume', stop=4)
    exact(scientific_state(full), scientific_state(resumed))
    control = run(ROOT, prefix, task, extra, tmp_path/'baseline', stop=4)
    assert any(not torch.equal(p, control['model_state_dict'][k]) for k, p in full['model_state_dict'].items())
    assert all(torch.isfinite(p).all() for p in full['model_state_dict'].values())


def test_recovery_unchanged_at_fixed_parameters(tmp_path, monkeypatch):
    from experiments import token_train as trainer
    _, task, extra = recipe(tmp_path, 'ssa')
    original = trainer.flush_recovery
    observed = []

    def record(*args, **kwargs):
        # Includes the selected failing rows: this checks the trigger as well as the flush.
        inputs = [(r[0].clone(), r[1].clone()) for r in args[2]]
        result = original(*args, **kwargs)
        observed.append((inputs, tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x
                                       for x in result[:10])))
        return result

    monkeypatch.setattr(trainer, 'flush_recovery', record)
    for weight in (1, 2, 4):
        monkeypatch.setattr(sys, 'argv', [*TOKEN, *shlex.split(COMMON+' '+task+' '+extra),
            '--lr', '0', '--vt-answer-weight', str(weight), '--exit-after-epoch', '4',
            '--save-dir', str(tmp_path/f'weight{weight}'), '--wandb-name', 'check'])
        with pytest.raises(SystemExit) as stopped:
            trainer.main()
        assert stopped.value.code == 75
        assert observed and sum(x[1][7] for x in observed) > 0  # Nonempty recovery buffers.
        if weight == 1:
            control = observed.copy(); observed.clear()
        else:
            exact(control, observed)
            observed.clear()


@pytest.mark.parametrize('extra', ['--oracle-warmup', '--distill-frac .5'])
def test_unsupported_auxiliary_recipes_fail_early(monkeypatch, extra):
    from experiments.token_train import parse_args, validate_args
    monkeypatch.setattr(sys, 'argv', ['token_train', '--task', 'lm_vt',
                                     '--vt-answer-weight', '2', *shlex.split(extra)])
    with pytest.raises(ValueError, match='twin distillation or oracle warmup'):
        validate_args(parse_args())
