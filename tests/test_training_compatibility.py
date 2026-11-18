"""Small real CLI runs: complete state and resume.

Every subprocess uses one CPU thread. No W&B, cluster, or full-size dataset is used.
"""
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from test_ssa_semi_factory import exact

COMMON = ('--context-length 64 --max-seq-len 128 --train-examples 16 --batch-size 4 '
          '--n-layers 1 --d-model 32 --n-heads 2 --d-ff 64 --dropout 0 '
          '--chunk-size 4 --mem-chunks 2 --window-chunks 1 --device cpu --seed 2 '
          '--epochs 4 --lr 1e-3 --generation-examples 2 --locality-examples 2 '
          '--stop-at-exact 0 --no-curriculum-evict --noise-every 0')
TOKEN = ['experiments/token_train.py', '--scorer-layers', '1', '--scorer-dim', '16',
         '--recovery-warmup', '0', '--recovery-defer', '2', '--search-rows', '4',
         '--no-cuda-graphs', '--max-head-frac', '0']
COPY = '--task copy --num-needles 2 --needle-length 2 --haystack noise_text'


def run(root, prefix, task, extra, dest, stop=3):
    env = {**os.environ, 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1', 'VECLIB_MAXIMUM_THREADS':'1',
           'PYTHONPATH':str(root), 'WANDB_MODE':'disabled'}
    cmd = [sys.executable, *prefix, *shlex.split(COMMON+' '+task+' '+extra), '--save-dir', str(dest),
           '--wandb-name','check', '--exit-after-epoch',str(stop)]
    result = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == (75 if stop else 0), (cmd, result.stdout[-3000:], result.stderr[-3000:])
    return torch.load(dest / ('check.resume.pt' if stop else 'check.pt'), weights_only=False, map_location='cpu')


def scientific_state(ck):
    state = {k:v for k,v in ck.items() if k != 'args'}
    saw = state.get('saw')
    if isinstance(saw, dict) and 'fresh' in saw:
        # SawtoothAnneal.fresh lists task-stage fresh-ramp windows; empty is the legacy schedule.
        assert saw['fresh'] == set(), saw['fresh']
        state['saw'] = {k:v for k,v in saw.items() if k != 'fresh'}
    return state


@pytest.mark.parametrize('arm', ['semi', 'semi_heads', 'transformer', 'gdn', 'hola'])
def test_atomic_training_and_resume(tmp_path, arm):
    task = '--task mqar --mqar-protocol zoology --mqar-vocab-size 128 --mqar-pairs 8 --val-examples 3'
    if arm.startswith('semi'):
        prefix=TOKEN; extra='--trigger-mode rank --accept-alpha 0 --anneal-frac .25 --anneal-soft-eval --anneal-distill-weight 1 --grad-checkpoint'
        if arm == 'semi_heads': extra='--retrieve --retrieve-dim 16 --head-decide --retrieve-propose 1 --grad-checkpoint'
    else:
        prefix=['-m','needle_task.train','--no-progress']; extra=''
        if arm in ('gdn','hola'):
            extra='--model-factory needle_task.gdn:build_gdn_model --n-heads 1 --grad-checkpoint'
            if arm == 'hola': extra+=' --gdn-evict betae --gdn-cache-w 4 --gdn-block 4'
    full = run(ROOT, prefix, task, extra, tmp_path/'full', stop=4)
    run(ROOT, prefix, task, extra, tmp_path/'resume', stop=2)
    resumed = run(ROOT, prefix, task, extra, tmp_path/'resume', stop=4)
    exact(scientific_state(full), scientific_state(resumed))
    final = run(ROOT, prefix, task, extra, tmp_path/'resume', stop=0)
    exact(full['model_state_dict'], final['model_state_dict'])
    assert full['args']['val_examples'] == 3
    for p in full['model_state_dict'].values(): assert torch.isfinite(p).all()


@pytest.mark.parametrize('extra', [
    '--anneal-frac .25 --anneal-soft-eval --anneal-distill-weight 1 --quest-shadow --quest-topk 2',
    '--recovery-defer 0 --scorer-ema-decay .9 --evict-sample-temp .8 --noise-every 2',
    '--split-opt --detach-scorer-emb --position-mode reindex',
    '--retrieve --retrieve-dim 16 --head-decide --retrieve-propose 1',
])
def test_ssa_dropout_complete_training_and_resume(tmp_path, extra):
    task = '--task mqar --mqar-protocol zoology --mqar-vocab-size 128 --mqar-pairs 8 --val-examples 3'
    extra += ' --dropout .1 --trigger-mode rank --accept-alpha 0 --grad-checkpoint'
    full = run(ROOT, TOKEN, task, extra, tmp_path/'full', stop=4)
    run(ROOT, TOKEN, task, extra, tmp_path/'resume', stop=2)
    resumed = run(ROOT, TOKEN, task, extra, tmp_path/'resume', stop=4)
    exact(scientific_state(full), scientific_state(resumed))
    final = run(ROOT, TOKEN, task, extra, tmp_path/'resume', stop=0)
    exact(full['model_state_dict'], final['model_state_dict'])
    assert all(torch.isfinite(p).all() for p in full['model_state_dict'].values())
