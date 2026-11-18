import os
import sys
from types import SimpleNamespace

import pytest

from needle_task.slm import launch
from needle_task.slm.launch import supervise, requeue_allowed, slurm_command


def test_watchdog_stops_stalled_child(tmp_path):
    heartbeat, stop = tmp_path/'heartbeat', tmp_path/'stop'
    command = [sys.executable, '-c', 'import time; time.sleep(30)']
    assert supervise(command, heartbeat, stop, idle=.1, grace=.1, poll=.01) == 75
    assert stop.exists()


def test_clean_child_preserves_exit_status(tmp_path):
    for status in (0, 2, 75):
        assert supervise([sys.executable, '-c', f'raise SystemExit({status})'],
                         tmp_path/'heartbeat', tmp_path/'stop', idle=2, grace=.1, poll=.01) == status


def test_retry_limit_and_progress_reset(tmp_path):
    state = tmp_path/'retries.json'
    assert [requeue_allowed(state, 12, maximum=3) for _ in range(4)] == [True, True, True, False]
    assert requeue_allowed(state, 13, maximum=3)
    assert requeue_allowed(state, 13, maximum=3, planned=True)


def test_slurm_launch_runs_eight_standalone_workers(tmp_path, monkeypatch):
    monkeypatch.setenv('SLURM_NNODES', '1')
    monkeypatch.setenv('SLURM_GPUS_ON_NODE', '8')
    monkeypatch.setenv('SLURM_NTASKS', '1')
    for key in ('SLURM_JOB_ID', 'MASTER_ADDR', 'MASTER_PORT'):
        monkeypatch.delenv(key, raising=False)
    command = slurm_command(tmp_path/'config.json', tmp_path/'run')
    assert command == [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
        '--nproc-per-node=8', '--max-restarts=0', '--module', 'needle_task.slm.launch', 'worker',
        '--config', str(tmp_path/'config.json'), '--output', str(tmp_path/'run')]
    monkeypatch.setenv('SLURM_NTASKS', '8')
    with pytest.raises(ValueError):
        slurm_command(tmp_path/'config.json', tmp_path/'run')
    monkeypatch.setenv('SLURM_NTASKS', '1'); monkeypatch.setenv('SLURM_NNODES', '2')
    with pytest.raises(ValueError):
        slurm_command(tmp_path/'config.json', tmp_path/'run')


def test_supervisor_does_not_require_external_rendezvous(tmp_path, monkeypatch):
    commands = []
    for key, value in dict(SLURM_NNODES='1', SLURM_NTASKS='1', SLURM_GPUS_ON_NODE='8', SLURM_JOB_ID='123456',
                           SSA_STOP_FILE='unused', TORCH_NCCL_ASYNC_ERROR_HANDLING='0').items():
        monkeypatch.setenv(key, value)
    for key in ('SLURM_JOB_NODELIST', 'MASTER_ADDR', 'MASTER_PORT'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(launch, 'supervise', lambda command, *a, **kw: commands.append(command) or 0)
    monkeypatch.setattr(sys, 'argv', ['launch', 'supervise', '--config', str(tmp_path/'config'),
                                     '--output', str(tmp_path/'run')])
    with pytest.raises(SystemExit) as status:
        launch.main()
    assert status.value.code == 0 and '--standalone' in commands[0]
    assert 'MASTER_ADDR' not in os.environ and 'MASTER_PORT' not in os.environ


def test_worker_selects_torchrun_local_rank_and_preserves_global_rank(tmp_path, monkeypatch):
    from needle_task.slm import train
    selected, calls = [], []
    cuda = SimpleNamespace(device_count=lambda: 8, set_device=selected.append,
                           get_device_name=lambda i: f'GPU {i}')
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda))
    for key, value in dict(RANK='6', WORLD_SIZE='8', LOCAL_RANK='6', SLURM_PROCID='0',
                           SLURM_NTASKS='1').items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(launch, 'configure_kernel_cache', lambda: None)
    monkeypatch.setattr(train, 'main', lambda: calls.append(list(sys.argv)))
    monkeypatch.setattr(sys, 'argv', ['worker-test'])
    (tmp_path/'latest.pt').touch()
    launch.worker(tmp_path/'config.json', tmp_path)
    assert selected == [6] and os.environ['RANK'] == '6' and os.environ['WORLD_SIZE'] == '8'
    assert os.environ['LOCAL_RANK'] == '6'
    assert calls[0][1:] == ['--config', str(tmp_path/'config.json'), '--output', str(tmp_path),
                           '--device', 'cuda', '--resume']


@pytest.mark.parametrize('world,visible,local', [(2, 8, 0), (8, 4, 0), (8, 8, 8), (8, 8, -1)])
def test_invalid_worker_topology_fails_before_selecting_device(world, visible, local, monkeypatch):
    selected = []
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(
        device_count=lambda: visible, set_device=selected.append)))
    for key, value in dict(RANK='0', WORLD_SIZE=str(world), LOCAL_RANK=str(local)).items():
        monkeypatch.setenv(key, value)
    with pytest.raises((ValueError, RuntimeError)):
        launch.configure_distributed_device()
    assert not selected


def test_four_gpu_allocation_launches_exactly_four_workers(tmp_path, monkeypatch):
    for key, value in dict(SLURM_NNODES='1', SLURM_NTASKS='1', SLURM_GPUS_ON_NODE='4',
                           SLURM_JOB_GPUS='1,2,3,7', CUDA_VISIBLE_DEVICES='0,1,2,3').items():
        monkeypatch.setenv(key, value)
    command = slurm_command(tmp_path/'config', tmp_path/'run')
    assert command[0] == sys.executable and 'srun' not in command
    assert '--nproc-per-node=4' in command and '--standalone' in command
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0,1,2,3'
    monkeypatch.setenv('SLURM_GPUS_ON_NODE', '3')
    with pytest.raises(ValueError):
        slurm_command(tmp_path/'config', tmp_path/'run')


def test_four_gpu_worker_selects_assigned_local_device(monkeypatch):
    selected = []
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(
        device_count=lambda: 4, set_device=selected.append)))
    for key, value in dict(RANK='3', WORLD_SIZE='4', LOCAL_RANK='3').items():
        monkeypatch.setenv(key, value)
    assert launch.configure_distributed_device() == (3, 4, 3)
    assert selected == [3]
