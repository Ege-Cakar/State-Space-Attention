"""Cosine endpoint, actual-training/resume, and journal contracts."""
import math
from types import SimpleNamespace

import pytest
import torch

from test_scale20_task_dropout import stories
from test_training_compatibility import ROOT, exact, run, scientific_state
from test_wandb_journal import trainer
from needle_task.train import lr_factor, schedule_factor, validate_lr_schedule

PREFIX = ['-m', 'needle_task.train', '--no-progress']
SCHEDULE = '--lr 3e-4 --lr-decay cosine --lr-min-frac 0.03333333333333334'


def task(tmp_path):
    return (f'--task lm_vt --text-path {stories(tmp_path/"stories.txt")} --context-length 256 '
            '--max-seq-len 512 --num-pairs 4 --num-triggered 2 --key-length 3 --value-length 2 '
            '--chain-length 1 --alias-query name --vt-lm-loss 1 --lm-split-docs --lm-samples 0 '
            '--fresh-data --curriculum --stage-max-epochs 1 --language-stage-epochs 1 --val-examples 4')


def test_ssa_uses_the_shared_schedule():
    # The SSA trainer schedules through the shared schedule_factor (lr_factor plus an
    # optional hold); with no hold it is lr_factor exactly.
    from experiments.token_train import schedule_factor as ssa_schedule
    assert ssa_schedule is schedule_factor
    for epochs in (1, 2, 4, 100, 150, 240):
        for floor in (0., 1e-5 / 3e-4, .05, 1.):
            for decay in ('none', 'cosine'):
                factors = [lr_factor(e, epochs, decay, floor) for e in range(1, epochs+1)]
                plain = SimpleNamespace(epochs=epochs, lr_decay=decay, lr_min_frac=floor, lr_hold_epochs=0)
                assert [schedule_factor(plain, e) for e in range(1, epochs+1)] == factors
                assert factors[0] == 1 and all(a >= b for a,b in zip(factors, factors[1:]))
                assert factors[-1] == (floor if epochs > 1 and decay == 'cosine' else 1.)


def test_schedule_validation_and_resume_contract():
    args = SimpleNamespace(lr_decay='cosine', lr=3e-4, lr_min_frac=1e-5/3e-4, epochs=100, lr_hold_epochs=0)
    validate_lr_schedule(args, {'args': vars(args).copy()})
    for key, values in {'lr_min_frac': [-1., 1.1, math.nan, math.inf],
                        'lr': [0., -1., math.nan, math.inf], 'epochs': [0, -1]}.items():
        for value in values:
            with pytest.raises(ValueError):
                validate_lr_schedule(SimpleNamespace(**{**vars(args), key: value}))
    for key, value in [('lr_decay','none'), ('lr',1e-4), ('lr_min_frac',.1), ('epochs',150)]:
        with pytest.raises(ValueError, match='resume checkpoint'):
            validate_lr_schedule(args, {'args': {**vars(args), key: value}})
    with pytest.raises(ValueError, match='resume checkpoint'):
        validate_lr_schedule(SimpleNamespace(**{**vars(args), 'lr_decay':'none'}), {'args': vars(args)})
    legacy = {'args': {'lr': 3e-4, 'epochs':100}}
    validate_lr_schedule(SimpleNamespace(**{**vars(args), 'lr_decay':'none'}), legacy)
    with pytest.raises(ValueError, match='resume checkpoint'):
        validate_lr_schedule(args, legacy)


@pytest.mark.parametrize('checkpoint', ['', '--grad-checkpoint'])
def test_cosine_real_mkvt_updates_and_resume(tmp_path, checkpoint):
    data = task(tmp_path)
    extra = SCHEDULE+' --dropout .1 '+checkpoint
    full = run(ROOT, PREFIX, data, extra, tmp_path/'full', stop=4)
    first = run(ROOT, PREFIX, data, extra, tmp_path/'resume', stop=1)
    second = run(ROOT, PREFIX, data, extra, tmp_path/'resume', stop=2)
    resumed = run(ROOT, PREFIX, data, extra, tmp_path/'resume', stop=4)
    for epoch, ck in ((1, first), (2, second), (4, full)):
        assert ck['opt_state_dict']['param_groups'][0]['lr'] == 3e-4 * lr_factor(epoch, 4, 'cosine', 1e-5/3e-4)
    exact(scientific_state(full), scientific_state(resumed))
    constant = run(ROOT, PREFIX, data, '--lr 3e-4 --dropout .1 '+checkpoint, tmp_path/'constant', stop=4)
    assert any(not torch.equal(p, constant['model_state_dict'][k]) for k,p in full['model_state_dict'].items())
    assert all(torch.isfinite(p).all() for p in full['model_state_dict'].values())


@pytest.mark.parametrize('trainer', ['tx'], indirect=True)
def test_cosine_lr_is_checkpointed_before_publication(trainer):
    _, launch, cloud, dest = trainer
    flags = SCHEDULE.split()
    with pytest.raises(SystemExit) as exc:
        launch(*flags, '--exit-after-epoch', '2')
    assert exc.value.code == 75
    launch(*flags)
    epochs = [r for r in cloud.rows if 'epoch' in r]
    assert [r['epoch'] for r in epochs] == [1,2,3,4]
    assert [r['train/lr'] for r in epochs] == [3e-4 * lr_factor(e, 4, 'cosine', 1e-5/3e-4) for e in range(1,5)]
    ck = torch.load(dest/'check.resume.pt', weights_only=False)
    assert ck['done'] and ck['wandb_history']['finished']
    assert cloud.rows == ck['wandb_history']['rows']
