"""Run a small-scale paper experiment (3M, 20M, MKVT) from its config in configs/small/.

python experiments/config_small.py list
python experiments/config_small.py show ID
python experiments/config_small.py run ID --data-dir D --output-dir O [--wandb-mode online --wandb-project P
    --wandb-entity E] [--hola-root H] [--device DEV] [--dry-run]
python experiments/config_small.py pack IDS --budget-gb N --data-dir D --output-dir O [--devices 0,1] [...] [--dry-run]

Each run writes to O/ID/; a cued re-score reads its reader's checkpoint from O/<reader id>/.
"""
import argparse
import copy
import functools
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs' / 'small'
LALTE = ROOT / 'third_party' / 'lalte'
# third_party/lalte carries one training patch (PATCH.md); upstream rows run on a copy with it reversed.
LALTE_LAYER = 'fla/layers/gated_deltanet.py'
LALTE_PATCHED = "mode = self.mode if self.training else ('fused_recurrent' if q_len <= 64 else self.mode)"
LALTE_UPSTREAM = "mode = 'fused_recurrent' if q_len <= 64 else self.mode"
EXIT_PREEMPTED = 75  # needle_task.resume: the trainer checkpointed on request and stopped


@functools.cache
def _configs():
    return {c['id']: c for path in sorted(CONFIGS.glob('*.jsonl')) for c in map(json.loads, path.read_text().splitlines())}


def ids():
    return list(_configs())


def load(id):
    return copy.deepcopy(_configs()[id])


def fill(value, paths):
    """Replace {data_dir}, {hola_root} and {lalte_root} in every string of a config value."""
    if isinstance(value, dict):
        return {k: fill(v, paths) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, paths) for v in value]
    return re.sub(r'\{(\w+)\}', lambda m: paths[m.group(1)], value) if isinstance(value, str) else value


def plan(id, *, data_dir, output_dir, wandb_mode='offline', wandb_project=None, wandb_entity=None,
         hola_root=None, device=None):
    """Steps [{argv, env, cwd, writes}] that run config `id`; writes maps a path to the text to write first."""
    if wandb_mode not in ('offline', 'online'):
        raise ValueError('wandb_mode must be offline or online: the checkpoint journal needs a W&B run')
    cfg, out = load(id), Path(output_dir).resolve()
    run_dir, name = out / id, id.split('/', 1)[1]
    helper = lambda *argv: dict(argv=[sys.executable, '-m', 'experiments.config_small', *argv],
                                env={}, cwd=str(ROOT), writes={})
    if 'reader' in cfg:
        reader = cfg['reader'].split('/', 1)[1]
        return [helper('cued-eval', '--checkpoint', str(out / cfg['reader'] / f'{reader}.pt'),
                        '--seed', str(cfg['seed']), '--device', device or cfg['device'],
                        '--context-length', str(cfg['context_length']), '--examples', str(cfg['examples']),
                        '--output', str(run_dir / f'{name}.json'))]
    steps, backend, paths = [], cfg.get('backend'), {'data_dir': str(Path(data_dir).resolve())}
    if backend == 'hola':
        if hola_root is None:
            raise ValueError(f'{id} needs hola_root, a HOLA checkout at commit 7135e22')
        paths['hola_root'] = str(Path(hola_root).resolve())
    elif backend == 'lalte-patched':
        paths['lalte_root'] = str(LALTE)
    elif backend == 'lalte-upstream':
        paths['lalte_root'] = str(out / '_backends' / 'lalte-upstream')
        steps.append(helper('lalte-upstream', paths['lalte_root']))
    # Offline W&B files go next to the checkpoints instead of the working directory. The trainer checks the stop
    # file at the end of every epoch, so a stop request does not depend on signal delivery inside the trainer.
    env = {'WANDB_DIR': str(run_dir), 'SSA_STOP_FILE': str(run_dir / 'stop')}
    if backend:
        env['PYTHONPATH'] = os.pathsep.join(filter(None, (paths.get('hola_root') or paths['lalte_root'],
                                                          os.environ.get('PYTHONPATH'))))
    tail = ['--wandb', '--wandb-mode', wandb_mode, '--wandb-name', name,
            *(['--wandb-project', wandb_project] if wandb_project else []),
            *(['--wandb-entity', wandb_entity] if wandb_entity else []),
            *(['--device', device] if device else []), '--save-dir', str(run_dir)]
    launch = [sys.executable, *([cfg['entry']] if cfg['entry'].endswith('.py') else ['-m', cfg['entry']])]
    if 'spec' in cfg:  # thesis_train reads every argument, paths included, from the spec
        spec, spec_path = fill(cfg['spec'], paths), run_dir / 'spec.json'
        spec['benchmark_args'] += tail
        argv, writes = [*launch, '--spec', str(spec_path)], {str(spec_path): json.dumps(spec, indent=1) + '\n'}
    else:
        argv, writes = [*launch, *fill(cfg['args'], paths), *tail], {}
    return steps + [dict(argv=argv, env=env, cwd=str(ROOT), writes=writes)]


STOP_SIGNALS = (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)  # forwarded to the trainer (see execute)


def request_stop(step, process, signum):
    """Ask a running trainer to stop: write its stop file, then send the signal to the trainer alone."""
    if 'SSA_STOP_FILE' in step['env']:
        Path(step['env']['SSA_STOP_FILE']).write_text(signal.Signals(signum).name + '\n')
    process.send_signal(signum)


def clear_stop(step):
    """Drop a stop file left by an earlier stop, so it cannot stop the resumed run."""
    if 'SSA_STOP_FILE' in step['env']:
        Path(step['env']['SSA_STOP_FILE']).unlink(missing_ok=True)


def execute(steps):
    for i, step in enumerate(steps):
        for path, text in step['writes'].items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text)
        env = {**os.environ, **step['env']}
        if i < len(steps) - 1:
            subprocess.run(step['argv'], env=env, cwd=step['cwd'], check=True)
            continue
        # The trainer runs as a child in its own session, as under pack: SIGUSR1/SIGTERM sent to this process become a
        # stop request (it checkpoints at the end of its epoch and exits 75), and this process exits with the trainer's
        # code. A signal sent to this process group (timeout, a terminal, Slurm) reaches only this process, so the
        # trainer's helper processes (torch.compile workers) never get a signal they would die of; SIGINT is forwarded.
        clear_stop(step)
        child = subprocess.Popen(step['argv'], env=env, cwd=step['cwd'], start_new_session=True)
        forward = lambda signum, frame: request_stop(step, child, signum)
        previous = {s: signal.signal(s, forward) for s in STOP_SIGNALS}
        try:
            code = child.wait()
        finally:
            for s, handler in previous.items(): signal.signal(s, handler)
        sys.exit(code if code >= 0 else 128 - code)


def select(ids_arg):
    """Config ids listed in a file (one per line), or every id that starts with a prefix."""
    path = Path(ids_arg)
    chosen = ([line.strip() for line in path.read_text().splitlines() if line.strip()] if path.is_file()
              else [i for i in ids() if i.startswith(ids_arg)])
    unknown = [i for i in chosen if i not in _configs()]
    if unknown or not chosen:
        raise ValueError(f'unknown config ids: {unknown}' if unknown else f'no config id starts with {ids_arg!r}')
    return list(dict.fromkeys(chosen))


def finished(id, output_dir):
    """True once the trainer wrote <run>.done, or a re-score wrote its report."""
    name = id.split('/', 1)[1]
    return (Path(output_dir).resolve() / id / (f'{name}.json' if 'reader' in _configs()[id] else f'{name}.done')).exists()


def pack(chosen, *, budget_gb, devices, output_dir, dry_run=False, poll=5.0, popen=subprocess.Popen, **options):
    """Run configs concurrently, packed by their gpu_gb estimates: largest first, every device starts the first
    queued run that fits its remaining budget_gb (an idle device takes one regardless) and fills again when a run
    exits. Finished configs are skipped; a re-score waits until its reader has finished.
    Each run starts in its own session and hears of a stop only from the pack (see execute).
    Returns 0 when every config finished, 75 when stopped by SIGUSR1/SIGTERM/SIGINT, 1 on any failure or skip."""
    cfgs, out = _configs(), Path(output_dir).resolve()
    done = lambda i: finished(i, out)
    waiting = lambda i: 'reader' in cfgs[i] and not done(cfgs[i]['reader'])
    blocked = lambda i: waiting(i) and cfgs[i]['reader'] not in queue and cfgs[i]['reader'] not in live
    for i in chosen:
        if done(i):
            print(f'finished {i}', flush=True)
    queue = sorted((i for i in chosen if not done(i)), key=lambda i: -cfgs[i]['gpu_gb'])
    plans = {i: plan(i, output_dir=out, **options) for i in queue}
    live, failed, stopped, skipped, helpers, stop = {}, [], [], [], set(), []  # live: id -> (process, device, log)
    used = dict.fromkeys(devices, 0)
    if dry_run:
        for i in queue:
            gb, after = cfgs[i]['gpu_gb'], f" after {cfgs[i]['reader']}" if waiting(i) else ''
            print(f'skip {i}: reader not selected and not finished' if blocked(i) else f'would run {i} ({gb} GB){after}')
        skip = sum(map(blocked, queue))
        print(f'{len(queue) - skip} to run, {skip} to skip, on devices {",".join(devices)} with {budget_gb:g} GB each')
        return 0

    def forward(signum, frame):
        stop.append(signum)
        print(f'{signal.Signals(signum).name}: forwarded to {len(live)} running config(s); starting no more', flush=True)
        for i, (process, *_) in live.items():
            request_stop(plans[i][-1], process, signum)

    def start(i, device):
        *pre, step = plans[i]
        (out / i).mkdir(parents=True, exist_ok=True)
        log = open(out / i / f"{i.split('/', 1)[1]}.log", 'a')
        launch = lambda s: popen(s['argv'], env={**os.environ, **s['env'], 'CUDA_VISIBLE_DEVICES': device},
                                 cwd=s['cwd'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for s in pre:  # helper steps (the upstream laLTE build) run once per pack, before the trainer
            if tuple(s['argv']) not in helpers:
                if launch(s).wait():
                    log.close()
                    failed.append(i)
                    print(f'fail {i}: helper step {" ".join(s["argv"][3:4])} failed (log {log.name})', flush=True)
                    return
                helpers.add(tuple(s['argv']))
        if stop:  # a signal arrived during a helper step
            log.close()
            queue.insert(0, i)
            return
        for path, text in step['writes'].items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text)
        clear_stop(step)
        live[i] = (launch(step), device, log)
        if stop:  # a signal arrived while it was being launched
            request_stop(step, live[i][0], stop[-1])
        used[device] += cfgs[i]['gpu_gb']
        print(f'start {i} on device {device} ({cfgs[i]["gpu_gb"]} GB; {used[device]:g}/{budget_gb:g} GB, '
              f'{sum(d == device for _, d, _ in live.values())} running)', flush=True)

    previous = {s: signal.signal(s, forward) for s in STOP_SIGNALS}
    try:
        while (queue and not stop) or live:
            for i, (process, device, log) in list(live.items()):
                if (rc := process.poll()) is None:
                    continue
                log.close()
                used[device] -= cfgs[i]['gpu_gb']
                del live[i]
                if rc == 0 and done(i):
                    print(f'finish {i}', flush=True)
                elif rc == EXIT_PREEMPTED or -rc in stop:  # -rc: killed by the forwarded signal before handling it
                    stopped.append(i)
                    print(f'stopped {i} (exit {rc}); running it again resumes it', flush=True)
                else:
                    failed.append(i)
                    print(f'fail {i} (exit {rc}, log {log.name})', flush=True)
            for i in [i for i in queue if blocked(i) and not stop]:  # after a stop, unstarted is not skipped
                queue.remove(i)
                skipped.append(i)
                print(f"skip {i}: its reader {cfgs[i]['reader']} is not finished and not queued", flush=True)
            for device in devices:
                while not stop:
                    idle = all(d != device for _, d, _ in live.values())
                    i = next((i for i in queue if not waiting(i)
                              and (idle or used[device] + cfgs[i]['gpu_gb'] <= budget_gb)), None)
                    if i is None:
                        break
                    queue.remove(i)
                    start(i, device)
            if live or (queue and not stop):
                time.sleep(poll)
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    print(f'pack: {sum(map(done, chosen))} finished, {len(failed)} failed, {len(stopped)} stopped, '
          f'{len(skipped)} skipped, {len(queue)} not started', flush=True)
    return 1 if failed or skipped else EXIT_PREEMPTED if stopped or queue else 0


def lalte_upstream(dest):
    """Copy third_party/lalte with its patch line reversed; refuse unless the copy is upstream laLTE."""
    from needle_task.slm.thesis_lalte import LALTE_COMMIT, source_identity
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=dest.name + '.', dir=dest.parent))
        shutil.copytree(LALTE, tmp, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', 'PATCH.md'))
        layer = tmp / LALTE_LAYER
        text = layer.read_text()
        if text.count(LALTE_PATCHED) != 1:
            raise RuntimeError(f'{LALTE / LALTE_LAYER} does not carry the recorded patch line')
        layer.write_text(text.replace(LALTE_PATCHED, LALTE_UPSTREAM))
        try:
            tmp.rename(dest)
        except OSError:  # another run materialized it first
            if not dest.exists():
                raise
            shutil.rmtree(tmp)
    identity = source_identity(dest)
    if identity is None or identity[0] != LALTE_COMMIT:
        raise RuntimeError(f'{dest} is not upstream laLTE {LALTE_COMMIT}')
    return dest


def cued_eval(checkpoint, *, seed, device, context_length, examples, output):
    """Re-score a finished reader with thesis_cued_eval; its expected identity is read from that checkpoint."""
    import torch
    from experiments.slm.thesis_cued_eval import evaluate_checkpoint
    checkpoint, output = Path(checkpoint), Path(output)
    if output.exists():
        raise FileExistsError(output)
    run_id = torch.load(checkpoint.with_suffix('.resume.pt'), map_location='cpu', weights_only=True)['wandb_id']
    with checkpoint.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    result = evaluate_checkpoint(checkpoint, device=device, seed=seed, expected_id=run_id, expected_sha256=digest)
    if (result['dataset_config']['context_length'], result['examples']) != (context_length, examples):
        raise ValueError('Re-scoring changed the recorded context or example count')
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + '.tmp')
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(output)
    print(json.dumps(dict(name=result['name'], metrics=result['metrics'], output=str(output))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    sub.add_parser('show').add_argument('id')
    r = sub.add_parser('run')
    r.add_argument('id')
    k = sub.add_parser('pack', help='run many configs at once, packed onto GPUs by their gpu_gb estimates')
    k.add_argument('ids', help='a file of config ids, one per line, or an id prefix such as suite_3m/')
    k.add_argument('--budget-gb', type=float, required=True, help='GPU memory per device for the summed estimates')
    k.add_argument('--devices', default=os.environ.get('CUDA_VISIBLE_DEVICES') or '0',
                   help='comma-separated CUDA device ids (default: CUDA_VISIBLE_DEVICES, else 0)')
    for q in (r, k):
        q.add_argument('--data-dir', required=True, help='holds tinystories/TinyStories-train.txt and wikitext-103/wt103.txt')
        q.add_argument('--output-dir', required=True)
        q.add_argument('--wandb-mode', choices=('offline', 'online'), default='offline')
        q.add_argument('--wandb-project')
        q.add_argument('--wandb-entity')
        q.add_argument('--hola-root', help='HOLA checkout at commit 7135e22 (GDN, HOLA and hybrid rows)')
        q.add_argument('--dry-run', action='store_true', help='print what would run instead of running it')
    r.add_argument('--device', help='overrides the recorded --device cuda')
    sub.add_parser('lalte-upstream', help='internal step').add_argument('dest')
    e = sub.add_parser('cued-eval', help='internal step')
    for flag in ('--checkpoint', '--device', '--output'):
        e.add_argument(flag, required=True)
    for flag in ('--seed', '--context-length', '--examples'):
        e.add_argument(flag, type=int, required=True)
    a = p.parse_args()
    if a.command == 'list':
        print('\n'.join(ids()))
    elif a.command == 'show':
        print(json.dumps(load(a.id), indent=1))
    elif a.command in ('run', 'pack'):
        options = dict(data_dir=a.data_dir, output_dir=a.output_dir, wandb_mode=a.wandb_mode,
                       wandb_project=a.wandb_project, wandb_entity=a.wandb_entity, hola_root=a.hola_root)
        if a.command == 'pack':
            sys.exit(pack(select(a.ids), budget_gb=a.budget_gb, devices=a.devices.split(','), dry_run=a.dry_run, **options))
        steps = plan(a.id, device=a.device, **options)
        if a.dry_run:
            print(json.dumps(steps, indent=1))
        else:
            execute(steps)
    elif a.command == 'lalte-upstream':
        lalte_upstream(a.dest)
    else:
        cued_eval(a.checkpoint, seed=a.seed, device=a.device, context_length=a.context_length,
                  examples=a.examples, output=a.output)


if __name__ == '__main__':
    main()
