"""Single-node supervision: torchrun workers, durable resume, and bounded failure retries.

Under Slurm the allocation sets the worker count (four or eight GPUs) and failed jobs requeue;
elsewhere pass --nproc-per-node and rerun the same command to resume.
"""
import argparse
import atexit
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time

from .tracking import _atomic_json
from .shared_locks import lock_path


def configure_kernel_cache():
    # Shared home-directory Triton caches can contain incomplete cross-node entries.
    root = Path(tempfile.mkdtemp(prefix='slm-kernels-', dir=os.environ.get('SLURM_TMPDIR')))
    os.environ.update(TRITON_CACHE_DIR=str(root/'triton'), TORCHINDUCTOR_CACHE_DIR=str(root/'inductor'))
    atexit.register(shutil.rmtree, root, ignore_errors=True)


def supervise(command, heartbeat, stop_file, *, idle=1800, grace=300, poll=2):
    heartbeat, stop_file = Path(heartbeat), Path(stop_file)
    stop_file.unlink(missing_ok=True)
    started, deadline = time.time(), None
    child = subprocess.Popen(command, start_new_session=True)
    previous = {}

    def request(reason):
        nonlocal deadline
        if deadline is None:
            _atomic_json(stop_file, dict(reason=reason))
            deadline = time.monotonic()+grace
            print(f'[launcher] {reason}; requesting a checkpoint', flush=True)

    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        previous[sig] = signal.signal(sig, lambda number, _: request(signal.Signals(number).name))
    try:
        while child.poll() is None:
            updated = max(started, heartbeat.stat().st_mtime if heartbeat.exists() else started)
            if time.time()-updated > idle:
                request('training stopped making progress')
            if deadline is not None and time.monotonic() >= deadline:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=min(10, grace))
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                return 75
            time.sleep(poll)
        return child.returncode
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def requeue_allowed(path, step, *, maximum=3, planned=False):
    path = Path(path)
    old = json.loads(path.read_text()) if path.exists() else {}
    failures = old.get('failures', 0) if old.get('step') == step else 0
    # Planned time-limit stops with progress do not consume failure retries.
    if not planned or old.get('step') == step:
        failures += 1
    _atomic_json(path, dict(step=step, failures=failures))
    return failures <= maximum


def worker_command(config, output, nproc):
    if type(nproc) is not int or nproc < 1:
        raise ValueError('Positive integer worker count required')
    return [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc-per-node={nproc}',
            '--max-restarts=0', '--module', 'needle_task.slm.launch', 'worker',
            '--config', str(config), '--output', str(output)]


def slurm_command(config, output):
    if 'SLURM_GPUS_ON_NODE' not in os.environ:
        raise ValueError('Outside Slurm, pass --nproc-per-node')
    if any(int(os.environ.get(key, '0')) != 1 for key in ('SLURM_NNODES', 'SLURM_NTASKS')):
        raise ValueError('This launcher requires one Slurm node and one task')
    gpus = int(os.environ['SLURM_GPUS_ON_NODE'])
    if gpus not in (4, 8):
        raise ValueError('Expected four or eight GPUs on one node')
    # The batch allocation already exposes its GPUs; a nested srun can remap a subset.
    return worker_command(config, output, gpus)


def configure_distributed_device():
    import torch
    rank, world, local = (int(os.environ[key]) for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    visible = torch.cuda.device_count()
    if world < 1 or visible != world:
        raise RuntimeError(f'Expected one worker per visible GPU: '
                           f'world_size={world}, visible_gpus={visible}, '
                           f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}')
    if not 0 <= rank < world or not 0 <= local < world:
        raise ValueError('Invalid torchrun global or local rank')
    torch.cuda.set_device(local)
    return rank, world, local


def worker(config, output):
    configure_kernel_cache()
    import torch
    rank, _, local = configure_distributed_device()
    print(json.dumps(dict(rank=rank, local_rank=local, host=os.uname().nodename,
                         gpu=torch.cuda.get_device_name(local), visible=os.environ.get('CUDA_VISIBLE_DEVICES'))), flush=True)
    sys.argv = [sys.argv[0], '--config', str(config), '--output', str(output), '--device', 'cuda']
    if (output/'latest.pt').exists():
        sys.argv.append('--resume')
    from .train import main
    main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('supervise', 'worker', 'prepare'))
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--idle-seconds', type=float, default=1800)
    parser.add_argument('--grace-seconds', type=float, default=300)
    parser.add_argument('--max-requeues', type=int, default=3)
    parser.add_argument('--nproc-per-node', type=int, help='Worker count outside Slurm (default: the Slurm allocation)')
    args = parser.parse_args()
    config, output = args.config.resolve(), args.output.resolve()
    if args.mode == 'worker':
        worker(config, output)
        return
    operations = output.parent/'operations'/output.name
    operations.mkdir(parents=True, exist_ok=True)
    with lock_path(operations/'allocation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another allocation already owns this run directory')
        stop = operations/'stop.json'
        os.environ['SSA_STOP_FILE'] = str(stop)
        if args.mode == 'prepare':
            command = [sys.executable, '-m', 'needle_task.slm.stream', '--spec', str(config),
                       '--output', str(output), '--resume']
            heartbeat = output/'progress'
        else:
            os.environ['TORCH_NCCL_ASYNC_ERROR_HANDLING'] = '1'
            command = (slurm_command(config, output) if args.nproc_per_node is None
                       else worker_command(config, output, args.nproc_per_node))
            heartbeat = output/'progress'
        status = supervise(command, heartbeat, stop, idle=args.idle_seconds, grace=args.grace_seconds)
        history = json.loads((output/'metrics.json').read_text()) if (output/'metrics.json').exists() else []
        step = history[-1]['step'] if history else 0
        if args.mode == 'prepare' and (output/'preparation.json').exists():
            step = json.loads((output/'preparation.json').read_text())['tokens']
        planned = stop.exists() and json.loads(stop.read_text())['reason'] == 'SIGUSR1'
        job = os.environ.get('SLURM_JOB_ID')
        _atomic_json(operations/'last_exit.json', dict(job_id=job, status=status, step=step))
        # Syntax/configuration errors are terminal; transient worker failures are bounded.
        if job and status not in (0, 2) and requeue_allowed(operations/'retries.json', step,
                                                           maximum=args.max_requeues, planned=planned):
            subprocess.run(['scontrol', 'requeue', job], check=True)
        raise SystemExit(status)


if __name__ == '__main__':
    main()
