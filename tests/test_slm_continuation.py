"""A new task stage must preserve its completed pilot and resume exactly."""
import copy

import pytest
import torch

from needle_task.slm.data import file_hash, write_corpus, write_examples
from needle_task.slm.train import train, validate_run
from test_slm_train import run_config


@pytest.fixture
def pilot(tmp_path):
    cfg = run_config(tmp_path)
    write_corpus(tmp_path/'data', [list(range(32))*2], vocab_size=32, provenance={})
    train(cfg, tmp_path/'pretrain', device='cpu')
    write_examples(tmp_path/'tasks', [dict(input_ids=[2, 4, 6, 8], labels=[-100, -100, 6, 8])]*10,
                   vocab_size=32, provenance={})
    cfg.update(stage='finetune', family='mkvt', data=str(tmp_path/'tasks'),
               total_tokens=None, max_steps=5)
    ck = train(cfg, tmp_path/'pilot', device='cpu', init_checkpoint=tmp_path/'pretrain/latest.pt')
    cfg = copy.deepcopy(cfg)
    cfg.update(max_steps=3, soft_fraction=0., retain_checkpoints=True)
    cfg['protocol']['initialization'] = 'completed_finetune_continuation_v1'
    cfg['optimizer'].update(lr=.0002, warmup_steps=1)
    return cfg, tmp_path/'pilot/latest.pt', ck


def test_continuation_retains_optimizer_and_hard_counter_then_resumes_exactly(pilot, tmp_path):
    cfg, parent, old = pilot
    parent_sha = file_hash(parent)
    train(cfg, tmp_path/'cut', device='cpu', init_checkpoint=parent, stop_after=1)
    initial = torch.load(tmp_path/'cut/step-00000000.pt', weights_only=False)
    assert initial['step'] == 0 and initial['hard_steps'] == old['hard_steps']
    for key, value in old['model'].items():
        torch.testing.assert_close(initial['model'][key], value, rtol=0, atol=0)
    for key, state in old['optimizer']['state'].items():
        for field, value in state.items():
            torch.testing.assert_close(initial['optimizer']['state'][key][field], value, rtol=0, atol=0)
    continued = train(cfg, tmp_path/'cut', device='cpu', resume=True)
    full = train(cfg, tmp_path/'full', device='cpu', init_checkpoint=parent)
    assert file_hash(parent) == parent_sha
    assert continued['history'] == full['history']
    assert {row['phase'] for row in full['history']} == {'hard'}
    assert full['hard_steps'] == old['hard_steps'] + 3
    for key in full['model']:
        torch.testing.assert_close(continued['model'][key], full['model'][key], rtol=0, atol=0)
    assert full['provenance']['parent']['sha256'] == parent_sha


@pytest.mark.parametrize('problem', ['unfinished', 'recovery_buffer', 'optimizer', 'pretrain'])
def test_continuation_rejects_incompatible_parent(pilot, tmp_path, problem):
    cfg, parent, ck = pilot
    if problem == 'unfinished':
        ck['step'] -= 1
    elif problem == 'recovery_buffer':
        ck['rank_states'][0]['recovery_buffer'] = [{'unfinished': True}]
    elif problem == 'optimizer':
        cfg['optimizer']['betas'] = [.8, .95]
    else:
        ck['config']['stage'] = 'pretrain'
    altered = tmp_path/'altered.pt'
    torch.save(ck, altered)
    with pytest.raises(ValueError, match='[Cc]ontinuation'):
        train(cfg, tmp_path/'rejected', device='cpu', init_checkpoint=altered)
    assert not (tmp_path/'rejected/latest.pt').exists()


def test_hard_only_training_requires_explicit_continuation(pilot):
    cfg, _, _ = pilot
    validate_run(cfg)
    del cfg['protocol']['initialization']
    with pytest.raises(ValueError):
        validate_run(cfg)


def test_continuation_never_reenters_soft_phase(pilot):
    cfg, _, _ = pilot
    cfg['soft_fraction'] = .4
    cfg['max_steps'] = 5
    with pytest.raises(ValueError, match='[Cc]ontinuation'):
        validate_run(cfg)


def _ssa_worker(rank, root, cfg):
    from datetime import timedelta
    from pathlib import Path
    import torch.distributed as dist
    from test_slm_distributed_recovery import _equal
    torch.set_num_threads(1)
    root = Path(root)
    dist.init_process_group('gloo', init_method='file://'+str(root/'rendezvous'),
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        full = train(cfg, root/'full', device='cpu', init_checkpoint=root/'pilot/latest.pt')
        cut = train(cfg, root/'cut', device='cpu', init_checkpoint=root/'pilot/latest.pt', stop_after=2)
        assert any(state['recovery_buffer'] for state in cut['rank_states'])
        resumed = train(cfg, root/'cut', device='cpu', resume=True)
        for key in ('model', 'optimizer', 'history', 'rank_states', 'window_rows', 'hard_steps'):
            _equal(full[key], resumed[key])
        assert full['hard_steps'] == 7 and full['window_rows'] == 0
        assert sum(row['buffered_rows'] for row in full['history']) > 0
    finally:
        dist.destroy_process_group()


def test_ssa_continuation_changes_world_size_and_resumes_pending_recovery(tmp_path):
    from experiments.token_train import parse_args
    from test_slm_train import ssa_policy
    write_corpus(tmp_path/'data', [list(range(32))*16], vocab_size=32, provenance={})
    cfg = run_config(tmp_path, 'ssa')
    cfg.update(context=16, total_tokens=250, global_batch_tokens=64)
    cfg['ssa_training'] = ssa_policy()
    args = vars(parse_args([]))
    args.update(recovery_defer=2, recovery_warmup=0, recovery_liveness_epochs=0,
                trigger_mode='rank', recovery_frac=1., search_rows=2, recovery_weight=1.,
                quest_shadow=True, quest_topk=1)
    cfg['ssa_training']['recovery'] = args
    train(cfg, tmp_path/'pretrain', device='cpu')
    write_examples(tmp_path/'tasks', [dict(input_ids=list(range(16)), labels=[-100]*15+[15])]*20,
                   vocab_size=32, provenance={})
    cfg.update(stage='finetune', family='mkvt', data=str(tmp_path/'tasks'), total_tokens=None, max_steps=5)
    train(cfg, tmp_path/'pilot', device='cpu', init_checkpoint=tmp_path/'pretrain/latest.pt')
    cfg.update(max_steps=4, soft_fraction=0.)
    cfg['protocol']['initialization'] = 'completed_finetune_continuation_v1'
    torch.multiprocessing.spawn(_ssa_worker, args=(str(tmp_path), cfg), nprocs=2, join=True)
