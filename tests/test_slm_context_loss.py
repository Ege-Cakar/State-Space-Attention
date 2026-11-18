"""The auxiliary text objective preserves answer weighting, masks and resume."""
import copy

import pytest
import torch
import torch.nn.functional as F

from needle_task.slm import train as trainer
from needle_task.slm.data import write_corpus
from test_slm_multitask import config, corpus, equal_state
from test_slm_train import run_config, ssa_policy


def policy(tasks=('mkvt',)):
    return dict(weight=1., tasks=list(tasks), reduction='global_example_mean')


def fixture(tmp_path, architecture='transformer'):
    pre = run_config(tmp_path, architecture)
    if architecture == 'ssa':
        pre['ssa_training'] = ssa_policy()
    write_corpus(pre['data'], [list(range(32))*4], vocab_size=32, provenance={})
    trainer.train(pre, tmp_path/'parent', device='cpu')
    cfg = config(tmp_path, architecture)
    cfg.update(data=str(tmp_path/'tasks'))
    cfg['protocol'] = dict(tasks=['mkvt', 'mqar'], loss_reduction='global_example_mean',
                           context_language_loss=policy())
    corpus(cfg['data'], ({'task': 'mkvt'}, {'task': 'mqar'}))
    return cfg, tmp_path/'parent/latest.pt'


@pytest.mark.parametrize('bad', [dict(weight=-1.), dict(weight=float('nan')),
    dict(tasks=['mqar']), dict(tasks=['mkvt','mkvt']), dict(reduction='token_mean')])
def test_invalid_language_contract_is_rejected(tmp_path, bad):
    cfg = config(tmp_path)
    cfg['protocol'] = dict(tasks=['mkvt','mqar'], loss_reduction='global_example_mean',
                           context_language_loss={**policy(), **bad})
    with pytest.raises(ValueError, match='language|text'):
        trainer.validate_run(cfg)


def test_pretraining_rejects_auxiliary_task_language_policy(tmp_path):
    cfg = run_config(tmp_path)
    cfg['protocol']['context_language_loss'] = policy()
    with pytest.raises(ValueError, match='language|fine-tun'):
        trainer.validate_run(cfg)


def test_masks_and_gradients_match_separate_reference_losses():
    from needle_task.slm.context_loss import mixed_cross_entropy
    torch.manual_seed(3)
    logits = torch.randn(3, 7, 11, requires_grad=True)
    ids = torch.tensor([[0,2,3,4,5,0,0], [1,2,3,0,0,0,0], [2,3,4,5,6,7,8]])
    labels = torch.tensor([[-100,-100,-100,4,5,-100,-100],
                           [-100,-100,9,-100,-100,-100,-100],
                           [-100,-100,-100,-100,-100,7,8]])
    mask = torch.tensor([[1,1,1,1,1,0,0], [1,1,1,0,0,0,0], [1,1,1,1,1,1,1]]).bool()
    eligible = torch.tensor([True,False,True])
    answer, context, targets = mixed_cross_entropy(logits, ids, labels, mask, eligible, global_rows=3)
    raw = F.cross_entropy(logits[:,:-1].flatten(0,1), labels[:,1:].flatten(),
                          ignore_index=-100, reduction='none').reshape(3,-1)
    expected_context = sum(F.cross_entropy(logits[i,:-1][mask[i,1:] & (labels[i,1:]==-100)],
        ids[i,1:][mask[i,1:] & (labels[i,1:]==-100)]) for i in [0,2])/3
    torch.testing.assert_close(answer, raw, rtol=0, atol=0)
    torch.testing.assert_close(context, expected_context)
    assert targets == 6
    actual = trainer.reduce_supervised_loss(answer, labels[:,1:], reduction='global_example_mean',
                                             global_targets=5, global_rows=3) + context
    reference = (raw.sum(1)/(labels[:,1:]!=-100).sum(1)).mean() + expected_context
    torch.testing.assert_close(torch.autograd.grad(actual, logits, retain_graph=True)[0],
                               torch.autograd.grad(reference, logits)[0])


def test_ineligible_context_and_padding_have_zero_gradient():
    from needle_task.slm.context_loss import mixed_cross_entropy
    logits = torch.randn(2, 5, 8, requires_grad=True)
    ids = torch.tensor([[1,2,3,4,0], [1,2,3,4,0]])
    labels = torch.tensor([[-100,-100,-100,4,-100]]*2)
    mask = torch.tensor([[True,True,True,True,False]]*2)
    _, context, _ = mixed_cross_entropy(logits, ids, labels, mask, torch.tensor([True,False]), global_rows=2)
    grad = torch.autograd.grad(context, logits)[0]
    assert grad[0,:2].abs().sum() > 0
    assert not grad[1].any() and not grad[0,2:].any()


def test_single_text_example_matches_historical_auxiliary_loss():
    from needle_task.slm.context_loss import mixed_cross_entropy
    from needle_task.train import causal_text_loss
    ids = torch.tensor([[1,2,3,4,5,0,0]])
    labels = torch.tensor([[-100,-100,-100,4,5,-100,-100]])
    mask = ids != 0
    logits = torch.randn(1,7,8,requires_grad=True)
    _, actual, _ = mixed_cross_entropy(logits,ids,labels,mask,torch.tensor([True]),global_rows=1)
    historical = causal_text_loss(logits,ids,labels!=-100,0)
    torch.testing.assert_close(actual,historical)
    torch.testing.assert_close(torch.autograd.grad(actual,logits,retain_graph=True)[0],
                               torch.autograd.grad(historical,logits)[0])


def test_task_flags_preserve_order_and_reject_changed_metadata(tmp_path):
    from needle_task.slm.context_loss import context_task_flags
    from needle_task.slm.data import ExampleCorpus
    cfg, _ = fixture(tmp_path)
    data = ExampleCorpus(cfg['data'])
    assert context_task_flags(data,cfg).tolist() == [True,False]
    path = data.root / data.manifest['records']['path']
    path.write_text(path.read_text().replace('mkvt','khop'))
    with pytest.raises(ValueError,match='hash'):
        context_task_flags(data,cfg)


@pytest.mark.parametrize('architecture', ['transformer','ssa'])
def test_mixed_objective_changes_weights_and_resumes_exactly(tmp_path, architecture):
    cfg, parent = fixture(tmp_path, architecture)
    full = trainer.train(cfg, tmp_path/'full', device='cpu', init_checkpoint=parent)
    assert all(row['context_language_loss'] > 0 and row['context_language_examples']==1
               and row['context_language_targets']==7 for row in full['history'])
    assert all(row['task_plus_language_loss'] == pytest.approx(
        row['supervised_loss']+row['context_language_contribution']) for row in full['history'])
    trainer.train(cfg, tmp_path/'cut', device='cpu', init_checkpoint=parent, stop_after=3)
    resumed = trainer.train(cfg, tmp_path/'cut', device='cpu', resume=True)
    equal_state(full['model'], resumed['model']); equal_state(full['optimizer'], resumed['optimizer'])
    assert full['history'] == resumed['history']
    old = copy.deepcopy(cfg); del old['protocol']['context_language_loss']
    with pytest.raises(ValueError, match='identity'):
        trainer.train(old, tmp_path/'cut', device='cpu', resume=True)
    legacy = trainer.train(old, tmp_path/'legacy', device='cpu', init_checkpoint=parent)
    assert any(not torch.equal(v, legacy['model'][k]) for k,v in full['model'].items())


def test_microbatch_and_two_process_sums_match(tmp_path):
    cfg, parent = fixture(tmp_path)
    single = trainer.train(cfg, tmp_path/'single', device='cpu', init_checkpoint=parent)
    large = copy.deepcopy(cfg); large['micro_batch_size'] = 2
    merged = trainer.train(large, tmp_path/'merged', device='cpu', init_checkpoint=parent)
    torch.multiprocessing.spawn(worker, args=(cfg,str(parent),str(tmp_path/'ddp'),str(tmp_path/'rendezvous')),
                                nprocs=2, join=True)
    ddp = torch.load(tmp_path/'ddp/latest.pt', weights_only=False)
    for other in (merged,ddp):
        for k,v in single['model'].items():
            torch.testing.assert_close(v, other['model'][k], rtol=1e-5, atol=1e-6)
        for key in ('supervised_loss','context_language_loss','task_plus_language_loss'):
            assert [r[key] for r in single['history']] == pytest.approx([r[key] for r in other['history']], rel=1e-6)


def worker(rank,cfg,parent,output,rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2)
    try:
        trainer.train(cfg,output,device='cpu',init_checkpoint=parent)
    finally:
        torch.distributed.destroy_process_group()


def test_distributed_language_loss_resumes_pending_ssa_recovery(tmp_path):
    cfg,parent = fixture(tmp_path,'ssa')
    torch.multiprocessing.spawn(resume_worker,args=(cfg,str(parent),str(tmp_path)),nprocs=2,join=True)


def resume_worker(rank,cfg,parent,root):
    from pathlib import Path
    from test_slm_distributed_recovery import _equal
    root = Path(root); torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo',init_method='file://'+str(root/'rendezvous'),rank=rank,world_size=2)
    try:
        full = trainer.train(cfg,root/'full',device='cpu',init_checkpoint=parent)
        cut = trainer.train(cfg,root/'cut',device='cpu',init_checkpoint=parent,stop_after=3)
        assert any(state['recovery_buffer'] for state in cut['rank_states'])
        resumed = trainer.train(cfg,root/'cut',device='cpu',resume=True)
        for key in ('model','optimizer','history','rank_states','window_rows','hard_steps'):
            _equal(full[key],resumed[key])
        assert all(row['context_language_targets']==7 for row in full['history'])
    finally:
        torch.distributed.destroy_process_group()
