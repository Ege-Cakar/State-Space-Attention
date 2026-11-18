"""Fresh-data split isolation and exact checkpoint continuation."""
from dataclasses import replace

import pytest
import torch

from needle_task.config import DataConfig
from needle_task.data import CharTokenizer, NeedleDataset
from test_training_compatibility import ROOT, TOKEN, exact, run, scientific_state


def test_fresh_epochs_change_only_training_data():
    cfg = DataConfig(task='khop', context_length=100, max_seq_len=256, khop_k=(0,16),
                     payload_vocab_size=4, train_examples=8000, seed=0)
    tok = CharTokenizer(cfg)
    train, val, test = (NeedleDataset(cfg, split, tok) for split in ('train','val','test'))
    sample = lambda ds: [ds[i]['input_ids'].tolist() for i in range(8)]
    original, holdout = sample(train), (sample(val), sample(test))
    intervals = []
    for epoch in (1,2,72,73,240):
        train.refresh(epoch)
        current = sample(train)
        assert current != original
        resumed = NeedleDataset(cfg, 'train', tok); resumed.refresh(epoch)
        assert sample(resumed)==current
        assert (sample(val), sample(test))==holdout
        intervals.append(set(range(train.seed, train.seed+len(train))))
        original = current
    for i, seeds in enumerate(intervals):
        assert all(seeds.isdisjoint(other) for other in intervals[:i])
        for ds in (val, test):
            assert seeds.isdisjoint(range(ds.seed, ds.seed+len(ds)))
    other = NeedleDataset(replace(cfg, seed=1), 'train', tok); other.refresh(240)
    assert sample(other) != original


@pytest.mark.parametrize('arm', ['token_semi','transformer_bb','gdn','hola'])
def test_fresh_khop_exact_resume(tmp_path, arm):
    task = ('--task khop --context-length 100 --max-seq-len 256 --khop-k 0:16 '
            '--payload-vocab-size 4 --mem-chunks 30 --chunk-size 8 --val-examples 4')
    extra = '--fresh-data --grad-checkpoint'
    prefix = TOKEN if arm=='token_semi' else ['-m','needle_task.train','--no-progress']
    if arm=='token_semi':
        extra += (' --dropout .1 --trigger-mode rank --accept-alpha 0 --anneal-frac .5 '
                  '--anneal-soft-eval --anneal-distill-weight 1 --quest-shadow --quest-topk 2')
    elif arm=='transformer_bb':
        extra += ' --dropout .1'
    else:
        extra += ' --dropout 0 --model-factory needle_task.gdn:build_gdn_model --n-heads 1'
        if arm=='hola':
            extra += ' --n-heads 4 --gdn-evict betae --gdn-cache-w 184 --gdn-block 8'
    full = run(ROOT, prefix, task, extra, tmp_path/'full', stop=4)
    run(ROOT, prefix, task, extra, tmp_path/'resume', stop=2)
    resumed = run(ROOT, prefix, task, extra, tmp_path/'resume', stop=4)
    exact(scientific_state(full), scientific_state(resumed))
    assert full['args']['fresh_data'] and full['epoch']==4
    assert all(torch.isfinite(p).all() for p in full['model_state_dict'].values())
    fixed = run(ROOT, prefix, task, extra.replace('--fresh-data', ''), tmp_path/'fixed', stop=4)
    assert any(not torch.equal(p, fixed['model_state_dict'][k])
               for k,p in full['model_state_dict'].items())  # The trainer actually uses fresh data.
