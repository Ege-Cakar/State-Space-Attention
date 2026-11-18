"""Post-hoc correction reads finished weights and evaluates the final-stage dataset."""
import hashlib

import pytest
import torch

from experiments import token_train
from needle_task.ssa_semi import build_semi_model
from needle_task.train import model_config
from experiments.slm.thesis_eval import data_config
from needle_task.data import CharTokenizer


def checkpoint(tmp_path, mode='recency'):
    args = token_train.parse_args(['--task', 'cued_copy', '--context-length', '64',
        '--num-needles', '1', '--needle-length', '2', '--train-examples', '8',
        '--val-examples', '2', '--max-seq-len', '96', '--generation-examples', '2',
        '--n-layers', '1', '--d-model', '8', '--n-heads', '2', '--d-ff', '16',
        '--chunk-size', '4', '--mem-chunks', '2', '--window-chunks', '1',
        '--scorer-mode', 'semi', '--scorer-dim', '8', '--evict-mode', mode,
        '--curriculum', '--seed', '7', '--wandb-name', 'fixture', '--save-dir', str(tmp_path)])
    tok = CharTokenizer(data_config(args))
    model, scorer = build_semi_model(pad_id=tok.pad_id, scorer_dim=8,
        scorer_layers=args.scorer_layers, **model_config(args, tok.vocab_size))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    path = tmp_path / 'fixture.pt'
    torch.save(dict(args=vars(args), model_state_dict=model.state_dict(),
                    scorer_state_dict=scorer.state_dict()), path)
    torch.save(dict(done=True, epoch=1, wandb_id='abc123', wandb_history=dict(finished=True,
        rows=[{'epoch': 1, 'train/stage': 0, 'train/stage_len': 4},
              {'final/generation_exact': .75}])), tmp_path / 'fixture.resume.pt')
    (tmp_path / 'fixture.done').write_text('epoch 1\n')
    return path


@pytest.mark.parametrize('mode', ['recency', 'random'])
def test_correction_targets_requested_length_without_rewriting_checkpoint(tmp_path, mode):
    from experiments.slm.thesis_cued_eval import evaluate_checkpoint
    path = checkpoint(tmp_path, mode)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    options = dict(device='cpu', seed=7, expected_id='abc123', expected_sha256=before)
    report = evaluate_checkpoint(path, **options)
    assert report['checkpoint_sha256'] == before == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report['wandb_id'] == 'abc123' and report['training_stage'] == 0
    assert report['dataset_config']['context_length'] == 64
    assert report['dataset_config']['seed'] == 39602
    assert report['examples'] == 2 and report['split'] == 'val'
    assert report['metrics']['generation_exact'] == 0
    assert report['metrics']['generation_pos_acc'] == 0
    assert report['original_generation_exact'] == .75
    again = evaluate_checkpoint(path, **options)
    assert again['metrics'] == report['metrics']
    assert again['dataset_sha256'] == report['dataset_sha256']


def test_correction_refuses_unfinished_or_wrong_policy(tmp_path):
    from experiments.slm.thesis_cued_eval import evaluate_checkpoint
    path = checkpoint(tmp_path, 'learned')
    with pytest.raises(ValueError, match='FIFO or random'):
        evaluate_checkpoint(path, device='cpu', seed=7, expected_id='abc123',
                            expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path = checkpoint(tmp_path)
    path.with_suffix('.done').unlink()
    with pytest.raises(ValueError, match='completed'):
        evaluate_checkpoint(path, device='cpu', seed=7, expected_id='abc123',
                            expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize('mismatch', ['weights', 'identity', 'filename', 'oracle'])
def test_correction_rejects_mismatched_provenance_and_policy(tmp_path, mismatch):
    from experiments.slm.thesis_cued_eval import evaluate_checkpoint
    path = checkpoint(tmp_path)
    if mismatch == 'filename':
        ck = torch.load(path, weights_only=True)
        ck['args']['wandb_name'] = 'different'
        torch.save(ck, path)
    if mismatch == 'oracle':
        ck = torch.load(path, weights_only=True)
        ck['args']['oracle_membership'] = True
        torch.save(ck, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        evaluate_checkpoint(path, device='cpu', seed=7,
            expected_id='wrong' if mismatch == 'identity' else 'abc123',
            expected_sha256='wrong' if mismatch == 'weights' else digest)
