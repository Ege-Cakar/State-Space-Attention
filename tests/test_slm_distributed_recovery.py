"""Recovery sharding preserves global credit, serial sampling and failure atomicity."""
import copy
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist

from experiments.token_train import parse_args, recovery_item
from needle_task.slm import recovery
from needle_task.slm.models import make_model
from needle_task.slm.train import sum_gradients
from test_slm_models import tiny
from test_slm_recovery import controlled_flush, fixture


def test_recovery_rng_replay_resolves_plain_cuda_to_current_device(monkeypatch):
    # Use PyTorch's actual fork/get/set logic with in-memory device generators.
    # Passing None as a device ID would fail before entering the replay context.
    class Generator:
        def __init__(self, value): self.state = torch.tensor([value], dtype=torch.uint8)
        def get_state(self): return self.state.clone()
        def set_state(self, value): self.state = value.clone()
    generators = tuple(Generator(n) for n in range(3))
    monkeypatch.setattr(torch.cuda.random, '_lazy_init', lambda: None)
    monkeypatch.setattr(torch.cuda.random, '_lazy_call', lambda callback, **kwargs: callback())
    monkeypatch.setattr(torch.cuda, 'default_generators', generators)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 2)
    monkeypatch.setattr(torch.cuda.random, 'current_device', lambda: 2)
    cpu = torch.get_rng_state(); desired = torch.tensor([77], dtype=torch.uint8)
    with recovery._replay_rng((cpu, desired), torch.device('cuda')):
        assert torch.equal(generators[2].state, desired)
        torch.rand(3)
    assert torch.equal(torch.get_rng_state(), cpu)
    assert [g.state.item() for g in generators] == [0, 1, 2]


def _worker(rank, rendezvous, case, micro):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+rendezvous,
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        if case == 'sampled':
            torch.manual_seed(3)
            model = make_model(tiny('ssa')).double()
            ids = torch.randint(1, 32, (3, 16))
            bank = [recovery_item(ids, torch.ones_like(ids, dtype=torch.bool), [[], [], []],
                                  target_ids=(ids+1)%32)]
            args = parse_args([])
            args.search_rows = 2; args.recovery_accept = 1.; args.recovery_weight = 1.
            args.quest_shadow = True; args.quest_topk = 1
            for p in model.parameters():
                p.grad = torch.full_like(p, .01)
        else:
            model, bank, args = fixture()
            recovery.flush_recovery = controlled_flush
            if case == 'empty_rank':
                bank = [tuple(value[:1] for value in bank[0])]
            if case == 'uniform':
                args.credit_advantage = 'uniform'
        original_bank = list(bank)
        reference = copy.deepcopy(model)
        for p, q in zip(model.parameters(), reference.parameters()):
            q.grad = None if p.grad is None else p.grad.clone()
            if p.grad is not None:
                p.grad.div_(2)  # Each rank contributes half the independently known main gradient.
        main = [p.grad for p in model.parameters()]
        values = [None if g is None else g.clone() for g in main]
        temperature = .7 if case == 'sampled' else 0.
        torch.manual_seed(1701); initial_rng = torch.get_rng_state()
        expected = recovery.bounded_recovery(reference, list(bank), args, torch.device('cpu'),
            norm_n=12, sample_temp=temperature, micro_batch_size=micro)
        serial_rng = torch.get_rng_state()
        torch.set_rng_state(initial_rng)
        def progress():
            if rank == 1 and case == 'failure':
                raise RuntimeError('injected rank-one failure')
        if case == 'failure':
            with pytest.raises(RuntimeError, match='rank-one failure'):
                recovery.bounded_recovery(model, bank, args, torch.device('cpu'), norm_n=12,
                    sample_temp=temperature, micro_batch_size=micro, distributed=True,
                    progress_callback=progress)
            assert len(bank) == len(original_bank) and all(a is b for a, b in zip(bank, original_bank))
            for p, grad, value in zip(model.parameters(), main, values):
                assert p.grad is grad
                if grad is not None:
                    torch.testing.assert_close(grad, value, rtol=0, atol=0)
            return
        actual = recovery.bounded_recovery(model, bank, args, torch.device('cpu'), norm_n=12,
            sample_temp=temperature, micro_batch_size=micro, distributed=True)
        assert not bank
        torch.testing.assert_close(torch.get_rng_state(), serial_rng if rank == 0 else initial_rng,
                                   rtol=0, atol=0)
        sum_gradients(model.parameters())
        for p, q in zip(model.parameters(), reference.parameters()):
            if q.grad is None:
                assert p.grad is None or not p.grad.count_nonzero()
            else:
                torch.testing.assert_close(p.grad, q.grad, rtol=1e-10, atol=1e-11)
        keys = ['buffered', 'recovered', 'searched', 'accepted_rows', 'advantage_sum']
        counts = torch.tensor([actual[key] for key in keys], dtype=torch.float64)
        dist.all_reduce(counts)
        torch.testing.assert_close(counts, torch.tensor([expected[key] for key in keys],
                                                       dtype=torch.float64), rtol=1e-12, atol=1e-12)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('case,micro', [('relative',1), ('relative',2), ('uniform',2),
                                      ('empty_rank',2), ('failure',1), ('sampled',1), ('sampled',2)])
def test_distributed_recovery_matches_serial_and_reports_rank_failures(tmp_path, case, micro):
    torch.multiprocessing.spawn(_worker, args=(str(tmp_path/'rendezvous'),case,micro),
                                nprocs=2, join=True)


def _equal(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _equal(x, y)
    else:
        assert a == b


def _resume_worker(rank, root, cfg):
    from needle_task.slm.train import train
    torch.set_num_threads(1)
    root = Path(root)
    dist.init_process_group('gloo', init_method='file://'+str(root/'rendezvous'),
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        original = recovery.bounded_recovery
        work = []
        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            work.append(result['buffered'])
            return result
        recovery.bounded_recovery = record
        full = train(cfg, root/'full', device='cpu')
        cut = train(cfg, root/'cut', device='cpu', stop_after=3)
        assert any(state['recovery_buffer'] for state in cut['rank_states'])
        resumed = train(cfg, root/'cut', device='cpu', resume=True)
        for key in ('model', 'optimizer', 'history', 'rank_states', 'window_rows', 'hard_steps'):
            _equal(full[key], resumed[key])
        assert work and sum(work) > 0  # The actual trainer must give both ranks recovery work.
    finally:
        dist.destroy_process_group()


def test_distributed_trainer_resumes_nonempty_recovery_bank_exactly(tmp_path):
    from needle_task.slm.data import write_corpus
    from test_slm_train import run_config, ssa_policy
    write_corpus(tmp_path/'data', [list(range(32))*16], vocab_size=32, provenance={})
    cfg = run_config(tmp_path, 'ssa')
    cfg.update(context=16, total_tokens=250, global_batch_tokens=64)
    cfg['ssa_training'] = ssa_policy()
    args = vars(parse_args([]))
    args.update(recovery_defer=2, recovery_warmup=0, recovery_liveness_epochs=0,
                trigger_mode='rank', recovery_frac=1., search_rows=2, recovery_weight=1.,
                quest_shadow=True, quest_topk=1)
    cfg['ssa_training']['recovery'] = args
    torch.multiprocessing.spawn(_resume_worker, args=(str(tmp_path),cfg), nprocs=2, join=True)
