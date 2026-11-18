"""SSA token trainer: short curriculum, fixed-target evaluation, LR hold and resume."""
import subprocess
import sys

import pytest
import torch
from test_training_compatibility import ROOT

sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


def test_tiny_ssa_short_curriculum_with_target_eval_hold_and_resume(tmp_path):
    corpus = tmp_path / 'stories.txt'
    story = 'Once upon a time there was a girl named Lily. Lily had a dog named Max. "Come here, Max," said Lily. '
    corpus.write_text('<|endoftext|>'.join((story * 30) + str(i) for i in range(30)))
    save = tmp_path / 'ckpt'
    argv = ['experiments/token_train.py', '--scorer-layers', '1', '--scorer-dim', '16', '--scorer-mode', 'semi', '--accept-alpha', '0',
            '--search-rows', '4', '--recovery-defer', '2', '--recovery-warmup', '0', '--no-cuda-graphs', '--max-head-frac', '0',
            '--ste-centered', '--quest-shadow', '--quest-topk', '2', '--trigger-mode', 'rank', '--recovery-liveness-epochs', '0',
            '--anneal-frac', '0.03', '--anneal-soft-eval', '--anneal-distill-weight', '1.0',
            '--task', 'lm_vt', '--text-path', str(corpus), '--context-length', '1024', '--lm-split-docs', '--lm-min-doc-chars', '1024',
            '--num-pairs', '8', '--num-triggered', '8', '--key-length', '3', '--value-length', '2', '--chain-length', '1',
            '--alias-query', 'name', '--query-predictability', '1', '--train-examples', '16', '--val-examples', '4', '--vt-lm-loss', '1.0',
            '--curriculum', '--stage-gate', '0.9', '--stage-max-epochs', '5', '--haystack', 'filler', '--max-seq-len', '2048',
            '--stop-at-exact', '0', '--device', 'cpu', '--dropout', '.1', '--chunk-size', '8', '--mem-chunks', '4', '--window-chunks', '1',
            '--batch-size', '8', '--grad-clip', '1', '--fresh-data', '--noise-every', '0', '--epochs', '153', '--lr', '1e-4', '--seed', '0',
            '--generation-examples', '2', '--locality-examples', '2', '--n-layers', '1', '--d-model', '32', '--n-heads', '2', '--d-ff', '64',
            '--language-stage-epochs', '2', '--mkvt-short-curriculum', '--stage-tail', '50', '--eval-final-task', '--eval-language', '--lr-hold-epochs', '3',
            '--lm-name-randomize', '1', '--save-dir', str(save), '--wandb-name', 'tiny_ssa', '--exit-after-epoch', '7']
    result = subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 75, result.stderr[-3000:]
    ck = torch.load(save / 'tiny_ssa.resume.pt', map_location='cpu', weights_only=False)
    assert ck['epoch'] == 7 and ck['loop']['cur'][0] == 3 and ck['args']['mkvt_short_curriculum']
    assert result.stdout.count('final_target_exact=') == 7 and result.stdout.count('language_loss=') == 7 and 'curriculum stages' in result.stdout
    result = subprocess.run([sys.executable, *argv[:-2], '--exit-after-epoch', '8'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 75 and '[resume]' in result.stdout, result.stderr[-3000:]
    bad = subprocess.run([sys.executable, *argv[:-2], '--exit-after-epoch', '8', '--lr-hold-epochs', '4'], cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode != 0 and 'lr_hold_epochs' in bad.stderr
