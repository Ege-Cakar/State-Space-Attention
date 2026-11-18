"""Answer length must not change an example's weight in the selected objective."""
import copy

import pytest
import torch

from needle_task.slm import train as trainer
from test_slm_multitask import parent_fixture, equal_state
from test_slm_train import run_config


def test_equal_example_loss_and_gradients_ignore_answer_length():
    losses = torch.tensor([[2., 0., 0., 0.], [1., 1., 1., 1.]], requires_grad=True)
    labels = torch.tensor([[3, -100, -100, -100], [4, 4, 4, 4]])
    loss = trainer.reduce_supervised_loss(losses, labels, reduction='global_example_mean',
                                          global_targets=5, global_rows=2)
    assert loss.item() == 1.5
    gradient, = torch.autograd.grad(loss, losses)
    torch.testing.assert_close(gradient.sum(1), torch.tensor([.5, .5]))
    parts = [trainer.reduce_supervised_loss(losses[i:i+1], labels[i:i+1],
             reduction='global_example_mean', global_targets=5, global_rows=2) for i in range(2)]
    torch.testing.assert_close(sum(parts), loss)


def test_legacy_token_loss_is_preserved_and_empty_examples_rejected():
    losses = torch.tensor([[2., 0.], [1., 1.]])
    labels = torch.tensor([[3, -100], [4, 4]])
    actual = trainer.reduce_supervised_loss(losses, labels, reduction='global_supervised_token_mean',
                                            global_targets=3, global_rows=2)
    torch.testing.assert_close(actual, torch.tensor(4/3))
    with pytest.raises(ValueError, match='supervised'):
        trainer.reduce_supervised_loss(losses, labels.fill_(-100), reduction='global_example_mean',
                                       global_targets=3, global_rows=2)


@pytest.mark.parametrize('reduction', ['unknown', 'global_example_mean'])
def test_pretraining_cannot_silently_change_objective(tmp_path, reduction):
    cfg = run_config(tmp_path); cfg['protocol']['loss_reduction'] = reduction
    with pytest.raises(ValueError, match='loss|fine-tuning'):
        trainer.validate_run(cfg)


def test_balanced_training_differs_from_token_mean_and_resumes_exactly(tmp_path):
    cfg, parent, _ = parent_fixture(tmp_path)
    legacy = trainer.train(cfg, tmp_path/'legacy', device='cpu', init_checkpoint=parent)
    cfg['protocol']['loss_reduction'] = 'global_example_mean'
    full = trainer.train(cfg, tmp_path/'full', device='cpu', init_checkpoint=parent)
    assert any(not torch.equal(value, legacy['model'][key]) for key, value in full['model'].items())
    assert full['history'][0]['supervised_loss'] != full['history'][0]['nll']
    trainer.train(cfg, tmp_path/'cut', device='cpu', init_checkpoint=parent, stop_after=3)
    resumed = trainer.train(cfg, tmp_path/'cut', device='cpu', resume=True)
    equal_state(full['model'], resumed['model'])
    equal_state(full['optimizer'], resumed['optimizer'])
    assert full['history'] == resumed['history']
    larger = copy.deepcopy(cfg); larger['micro_batch_size'] = 2
    other = trainer.train(larger, tmp_path/'larger', device='cpu', init_checkpoint=parent)
    for key, value in full['model'].items():
        torch.testing.assert_close(value, other['model'][key], rtol=1e-5, atol=1e-6)


def test_balanced_two_process_matches_single(tmp_path):
    cfg, parent, _ = parent_fixture(tmp_path)
    cfg['protocol']['loss_reduction'] = 'global_example_mean'
    single = trainer.train(cfg, tmp_path/'single', device='cpu', init_checkpoint=parent)
    torch.multiprocessing.spawn(balanced_worker,
        args=(cfg, str(parent), str(tmp_path/'ddp'), str(tmp_path/'rendezvous')),
        nprocs=2, join=True)
    multi = torch.load(tmp_path/'ddp/latest.pt', weights_only=False)
    for key, value in single['model'].items():
        torch.testing.assert_close(value, multi['model'][key], rtol=1e-5, atol=1e-6)
    assert [row['supervised_loss'] for row in multi['history']] == pytest.approx(
        [row['supervised_loss'] for row in single['history']], rel=1e-6)


def balanced_worker(rank, cfg, parent, output, rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method='file://'+rendezvous, rank=rank, world_size=2)
    try:
        trainer.train(cfg, output, device='cpu', init_checkpoint=parent)
    finally:
        torch.distributed.destroy_process_group()
