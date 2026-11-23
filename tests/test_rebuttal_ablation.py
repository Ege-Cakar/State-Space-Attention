"""The component-ablation arms: each is the equal-recovery pilot with exactly its one declared change."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'experiments'))
import config_400m as C  # noqa: E402
from needle_task.slm import rebuttal_ablation as ra  # noqa: E402
from needle_task.slm.models import make_model  # noqa: E402
from needle_task.slm.train import validate_run  # noqa: E402

ARMS = sorted(ra.CHANGES)
CONTROL = 'posttrain/pilot/ssa-equal-recovery'
config = lambda arm: C.chain('posttrain/ablation/'+arm.replace('_', '-'), '/DATA')


def flat(d, pre=()):
    return {k: v for key, value in d.items()
            for k, v in (flat(value, pre+(key,)).items() if isinstance(value, dict) else [(pre+(key,), value)])}


def test_every_arm_has_a_config():
    assert [i.split('/')[-1].replace('-', '_') for i in C.ids() if i.startswith('posttrain/ablation/')] == ARMS


@pytest.mark.parametrize('arm', ARMS)
def test_each_arm_makes_exactly_its_change(arm):
    cfg = config(arm); control = ra.reference_config(cfg)
    assert dict(control, wandb=None) == dict(C.chain(CONTROL, '/DATA'), wandb=None)  # the pilot, under the arm's run name
    a, b = flat(control), flat(cfg)
    changed = {k for k in a.keys() | b.keys() if a.get(k, ra.ABSENT) != b.get(k, ra.ABSENT)}
    declared = {path for path, _ in ra.CHANGES[arm]}
    marker = {k for k in changed if k[:2] == ('protocol', ra.KEY)}
    recovery = {k for k in changed if k[:2] == ('ssa_training', 'recovery')} if arm == 'no_recovery' else set()
    assert changed - marker - recovery == declared - {('ssa_training', 'recovery')} | {('wandb', 'name')}
    validate_run(cfg)


def test_score_modes_reach_the_scorer():
    with torch.device('meta'):
        for arm, mode in (('entry_scores', 'entry'), ('chunk_scores', 'chunk'), ('no_ste', 'rescore')):
            assert make_model(config(arm)['model']).scorer.mode == mode


def test_tampering_is_rejected():
    cfg = config('no_ste'); cfg['optimizer']['lr'] *= 2
    with pytest.raises(ValueError):
        ra.reference_config(cfg)
    cfg = config('hard_only'); cfg['protocol'][ra.KEY]['arm'] = 'no_ste'
    with pytest.raises(ValueError):
        ra.reference_config(cfg)


def test_hard_only_is_the_only_arm_without_a_soft_phase():
    assert config('hard_only')['soft_fraction'] == 0 and C.chain(CONTROL, '/DATA')['soft_fraction'] == 0.4
    cfg = config('no_ste'); cfg['soft_fraction'] = 0
    with pytest.raises(ValueError):
        validate_run(cfg)
