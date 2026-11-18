"""Actual parameter counts and MKVT dropout resume."""

import torch

from test_scale20_task_dropout import ROOT, stories
from test_training_compatibility import exact, run, scientific_state
from needle_task.ssa_semi import build_semi_model
from needle_task.model import build_model


def test_actual_parameter_counts():
    common = dict(vocab_size=97, pad_id=0, n_layers=6, n_heads=8, max_seq_len=2048, dropout=.1)
    with torch.device('meta'):
        reader, scorer = build_semi_model(**common, d_model=512, d_ff=1376, scorer_dim=320,
                                          scorer_layers=2, chunk_size=8, mem_chunks=30, window_chunks=1)
        bb = build_model(**common, d_model=512, d_ff=1376)
        larger = build_model(**common, d_model=576, d_ff=1703)
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert [count(m) for m in (reader, scorer, bb, larger)] == [19_044_352, 3_455_360, 19_028_992, 25_682_688]
    assert not {id(p) for p in reader.parameters()} & {id(p) for p in scorer.parameters()}


def test_transformer_mkvt_dropout_resume(tmp_path):
    task = (f'--task lm_vt --text-path {stories(tmp_path/"stories.txt")} --context-length 256 '
            '--max-seq-len 512 --num-pairs 4 --num-triggered 2 --key-length 3 --value-length 2 '
            '--chain-length 1 --alias-query name --vt-lm-loss 1 --lm-split-docs --lm-samples 0 '
            '--fresh-data --curriculum --stage-max-epochs 1 --language-stage-epochs 1 --val-examples 4')
    prefix = ['-m', 'needle_task.train', '--no-progress']
    extra = '--dropout .1 --grad-checkpoint'
    full = run(ROOT, prefix, task, extra, tmp_path/'full', stop=4)
    run(ROOT, prefix, task, extra, tmp_path/'resume', stop=2)
    resumed = run(ROOT, prefix, task, extra, tmp_path/'resume', stop=4)
    exact(scientific_state(full), scientific_state(resumed))
    assert all(torch.isfinite(p).all() for p in full['model_state_dict'].values())


def test_language_cap_preserves_default_and_changes_only_warmup(tmp_path):
    task = (f'--task lm_vt --text-path {stories(tmp_path/"stories.txt")} --context-length 256 '
            '--max-seq-len 512 --num-pairs 4 --num-triggered 2 --key-length 3 --value-length 2 '
            '--chain-length 1 --alias-query name --vt-lm-loss 1 --lm-split-docs --lm-samples 0 '
            '--fresh-data --curriculum --stage-max-epochs 2 --stage-gate 1 --val-examples 4')
    prefix = ['-m', 'needle_task.train', '--no-progress']
    new = run(ROOT, prefix, task, '--dropout .1', tmp_path/'new', stop=4)
    explicit = run(ROOT, prefix, task, '--dropout .1 --language-stage-epochs 2', tmp_path/'explicit', stop=4)
    exact(scientific_state(new), scientific_state(explicit))
    changed = run(ROOT, prefix, task, '--dropout .1 --language-stage-epochs 1', tmp_path/'changed', stop=1)
    unchanged = run(ROOT, prefix, task, '--dropout .1', tmp_path/'unchanged', stop=1)
    exact(changed['model_state_dict'], unchanged['model_state_dict'])
    exact(changed['opt_state_dict'], unchanged['opt_state_dict'])
    assert changed['loop']['cur'][0] == 1 and unchanged['loop']['cur'][0] == 0
