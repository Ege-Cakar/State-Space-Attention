"""The trainers score the final evaluation on the curriculum stage reached, as the recorded 3M runs did;
experiments/slm/thesis_cued_eval.py re-scores a checkpoint on the final stage (final_generation_dataset)."""
import sys

import pytest
import torch

from needle_task import train


@pytest.mark.parametrize('trainer', ['native', 'token'])
def test_final_generation_scores_the_stage_reached(tmp_path, monkeypatch, trainer):
    argv = ['--task', 'cued_copy', '--context-length', '64', '--num-needles', '1',
        '--needle-length', '2', '--max-seq-len', '96', '--train-examples', '8',
        '--val-examples', '2', '--batch-size', '4', '--epochs', '1', '--seed', '7',
        '--n-layers', '1', '--d-model', '8', '--n-heads', '2', '--d-ff', '16',
        '--chunk-size', '4', '--mem-chunks', '2', '--window-chunks', '1',
        '--curriculum', '--stage-max-epochs', '40', '--stage-gate', '1',
        '--device', 'cpu', '--noise-every', '0', '--no-progress', '--dropout', '0',
        '--generation-examples', '2', '--locality-examples', '2', '--ckpt-every', '1',
        '--save-dir', str(tmp_path), '--wandb-name', trainer]
    module = train
    if trainer == 'token':
        from experiments import token_train
        from needle_task import ssa_parallel
        monkeypatch.setattr(ssa_parallel, 'FLEX_ENABLED', False)
        module = token_train
        argv.remove('--no-progress')
        argv += ['--scorer-mode', 'semi', '--evict-mode', 'recency', '--no-flex',
                 '--no-cuda-graphs', '--recovery-max', '0', '--scorer-dim', '8']
    seen = []
    def generation(model, dataset, *args, **kwargs):
        seen.append(dataset)
        return 0.0
    monkeypatch.setattr(module, 'evaluate_generation', generation)
    if trainer == 'native':
        module.main(args=module.parse_args(argv))
    else:
        monkeypatch.setattr(sys, 'argv', ['token_train', *argv])
        module.main()
    assert len(seen) == 1
    # One epoch leaves the run on its first stage, which is shorter than the 64-token target.
    assert seen[0].cfg.context_length < 64 and seen[0].cfg.seed == 7
    checkpoint = torch.load(tmp_path / f'{trainer}.pt', weights_only=True)
    assert checkpoint['args']['epochs'] == 1


def test_final_dataset_preserves_completed_stage_and_explicit_fixed_target():
    from needle_task.config import DataConfig
    from needle_task.data import CharTokenizer
    cfg = DataConfig(task='cued_copy', context_length=64, num_needles=2,
                     needle_length=2, max_seq_len=96, seed=7, train_examples=8)
    tok = CharTokenizer(cfg)
    cur = train.Curriculum([{'context_length': 16}, {'context_length': 64}], 1, 40)
    cur.stage = 1
    expected = train.stage_loaders(cfg, cur.overrides, 1, tok, 4, 7)[2]
    actual = train.final_generation_dataset(cfg, cur, tok)
    assert torch.equal(actual[0]['input_ids'], expected[0]['input_ids'])
    fixed = train.final_generation_dataset(cfg, cur, tok, fixed_target=True)
    assert fixed.cfg.seed == 7 and fixed.cfg.context_length == 64
    assert cur.stage == 1
