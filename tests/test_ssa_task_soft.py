"""Second soft window at the task stage: fresh ramp, clocks, guards, and a tiny end-to-end run."""
import shlex
import subprocess
import sys
from argparse import Namespace

import pytest
import torch
from test_training_compatibility import ROOT

sys.path.insert(0, str(ROOT))
from experiments.token_train import SawtoothAnneal, parse_args, validate_args


def test_task_window_is_a_fresh_ramp_and_counts_soft_epochs():
    saw = SawtoothAnneal(4, 40, task_soft=(11, 14))
    assert saw.segments == [(1, 4), (11, 14)] and saw.fresh == {1}
    ramp = [saw.point(e) for e in range(1, 16)]
    assert ramp[:4] == [.25, .5, .75, 1.0] and ramp[4:10] == [None] * 6
    assert ramp[10:14] == pytest.approx([.25, .5, .75, 1.0]) and ramp[14] is None
    assert saw.soft_seen == 8                                       # hard clocks pause during both windows
    plain = SawtoothAnneal(4, 40)
    assert plain.segments == [(1, 4)] and plain.fresh == set() and [plain.point(e) for e in range(1, 6)] == [.25, .5, .75, 1.0, None]


def parsed(*extra):
    argv = shlex.split('--task lm_vt --epochs 339 --language-stage-epochs 68 --curriculum --mkvt-short-curriculum --stop-at-exact 0 '
                       '--stage-gate 0.9 --anneal-frac 0.3127 --text-path x --lm-split-docs --context-length 1024 --num-pairs 8 '
                       '--num-triggered 8 --key-length 3 --value-length 2 --chain-length 1 --alias-query name --vt-lm-loss 1 '
                       '--scorer-mode semi') + list(extra)
    sys.argv = ['token_train', *argv]
    return parse_args()


def test_guards():
    args = validate_args(parsed('--anneal-task-soft-epochs', '30'))
    assert int(round(args.anneal_frac * args.epochs)) == 106
    with pytest.raises(ValueError): validate_args(parsed('--anneal-task-soft-epochs', '-1'))
    with pytest.raises(ValueError): validate_args(parsed('--anneal-task-soft-epochs', '30', '--anneal-frac', '0'))
    with pytest.raises(ValueError): validate_args(parsed('--anneal-task-soft-epochs', '30', '--anneal-frac', '0.7'))   # 237 >= 205
    with pytest.raises(ValueError): validate_args(parsed('--anneal-task-soft-epochs', '140'))                          # ends past 339
    with pytest.raises(ValueError):
        a = parsed('--anneal-task-soft-epochs', '30'); a.mkvt_short_curriculum = False; validate_args(a)


def test_tiny_run_through_the_task_soft_window(tmp_path):
    corpus = tmp_path / 'stories.txt'
    story = 'Once upon a time there was a girl named Lily. Lily had a dog named Max. "Come here, Max," said Lily. '
    corpus.write_text('<|endoftext|>'.join((story * 30) + str(i) for i in range(30)))
    save = tmp_path / 'ckpt'
    argv = ['experiments/token_train.py', '--scorer-layers', '1', '--scorer-dim', '16', '--scorer-mode', 'semi', '--accept-alpha', '0',
            '--search-rows', '4', '--recovery-defer', '2', '--recovery-warmup', '0', '--no-cuda-graphs', '--max-head-frac', '0',
            '--ste-centered', '--quest-shadow', '--quest-topk', '2', '--trigger-mode', 'rank', '--recovery-liveness-epochs', '0',
            '--anneal-frac', '0.03', '--anneal-soft-eval', '--anneal-distill-weight', '1.0', '--anneal-task-soft-epochs', '2',
            '--task', 'lm_vt', '--text-path', str(corpus), '--context-length', '1024', '--lm-split-docs', '--lm-min-doc-chars', '1024',
            '--num-pairs', '8', '--num-triggered', '8', '--key-length', '3', '--value-length', '2', '--chain-length', '1',
            '--alias-query', 'name', '--query-predictability', '1', '--train-examples', '16', '--val-examples', '4', '--vt-lm-loss', '1.0',
            '--curriculum', '--stage-gate', '0.9', '--stage-max-epochs', '5', '--haystack', 'filler', '--max-seq-len', '2048',
            '--stop-at-exact', '0', '--device', 'cpu', '--dropout', '.1', '--chunk-size', '8', '--mem-chunks', '4', '--window-chunks', '1',
            '--batch-size', '8', '--grad-clip', '1', '--fresh-data', '--noise-every', '0', '--epochs', '153', '--lr', '1e-4', '--seed', '0',
            '--generation-examples', '2', '--locality-examples', '2', '--n-layers', '1', '--d-model', '32', '--n-heads', '2', '--d-ff', '64',
            '--language-stage-epochs', '2', '--mkvt-short-curriculum', '--stage-tail', '50', '--eval-final-task',
            '--save-dir', str(save), '--wandb-name', 'tiny_soft', '--exit-after-epoch', '9']
    result = subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 75, result.stderr[-3000:]
    assert 'task-stage soft window: epochs 7..8' in result.stdout
    lines = {int(l.split()[0].split('=')[1]): l for l in result.stdout.splitlines() if l.startswith('epoch=')}
    assert set(lines) == set(range(1, 10))
    assert 'rec=off' in lines[7] and 'rec=off' in lines[8] and 'rec=on' in lines[9]   # soft pauses recovery; it resumes at the handover
    ck = torch.load(save / 'tiny_soft.resume.pt', map_location='cpu', weights_only=False)
    assert ck['saw']['segments'] == [(1, 5), (7, 8)] and ck['saw']['soft_seen'] == 7
