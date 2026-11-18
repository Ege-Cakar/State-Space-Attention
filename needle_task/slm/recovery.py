"""Bounded deferred SSA credit with normalization across the complete global bank."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist

from experiments.token_train import flush_recovery
from .recovery_diagnostics import merge_counts
from needle_task.ssa_parallel import frozen_features, sweep_decisions


def _microbatches(bank, size):
    batch, count = [], 0
    for item in bank:
        start = 0
        while start < item[0].size(0):
            end = min(start+size-count, item[0].size(0))
            batch.append(tuple(value[start:end] for value in item))
            count += end-start; start = end
            if count == size:
                yield batch
                batch, count = [], 0
    if batch:
        yield batch


def _check_errors(error, world):
    if world == 1:
        if error is not None:
            raise error
        return
    errors = [None]*world
    dist.all_gather_object(errors, None if error is None else f'{type(error).__name__}: {error}')
    failures = [f'rank {rank}: {value}' for rank, value in enumerate(errors) if value is not None]
    if failures:
        raise RuntimeError('Distributed recovery failed; ' + '; '.join(failures)) from error


def _sampling_states(model, bank, size, temperature, device, autocast, rank, world):
    """Advance only rank zero's stream, as serial recovery did, and replay it per shard.

    The SLM scorer has no dropout; the sampled sweep is recovery's only global
    RNG consumer. Repeating just this sweep avoids changing sampled histories.
    """
    if world == 1 or temperature <= 0:
        return None
    states, error = [], None
    try:
        if rank == 0:
            with torch.no_grad(), autocast():
                for batch in _microbatches(bank, size):
                    states.append((torch.get_rng_state(),
                                   torch.cuda.get_rng_state(device) if device.type == 'cuda' else None))
                    length = max(item[0].size(1) for item in batch)
                    ids = torch.cat([torch.nn.functional.pad(item[0], (0, length-item[0].size(1)),
                                    value=model.reader.cfg.pad_id) for item in batch]).to(device)
                    feats = frozen_features(model.reader, ids, 'tokens')
                    sweep_decisions(model.scorer, feats, feats.size(1), model.reader.cfg,
                                    sample_temp=temperature)
    except Exception as exc:
        error = exc
    _check_errors(error, world)
    payload = [states]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


@contextmanager
def _replay_rng(state, device):
    if state is None:
        yield
        return
    index = device.index if device.index is not None else (torch.cuda.current_device() if device.type == 'cuda' else None)
    with torch.random.fork_rng(devices=[index] if device.type == 'cuda' else []):
        torch.set_rng_state(state[0])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state[1], device)
        yield


def bounded_recovery(model, bank, args, device, norm_n, sample_temp, micro_batch_size,
                     autocast=nullcontext, progress_callback=None, distributed=False):
    """Add weighted recovery gradients, consuming the CPU bank only after success.

    Each flush uses the unchanged search settings and global ``norm_n``. Relative
    credit's local row factor is removed before backward; accumulated recovery
    gradients receive the whole bank's factor before adding main-loss gradients.
    Main gradient references stay intact on search/backward/callback errors. Only
    one microbatch's inputs/graph live on device; no model-sized clones are made.
    Distributed callers supply the same global bank on every rank; microbatches
    are assigned round-robin, with serial sampling preserved for that batch size.
    Diagnostics stay rank-local; the caller sums them and the final gradients.
    Changing batch size can change sampling. ``searched`` counts candidates, while
    ``buffered`` counts rows passed to recovery, matching the trainer's old metric.
    """
    if type(micro_batch_size) is not int or micro_batch_size < 1 or norm_n <= 0:
        raise ValueError('Recovery micro_batch_size and norm_n must be positive')
    if args.rank_weight:
        raise ValueError('Bounded recovery does not support nonzero rank_weight')
    if args.credit_advantage not in ('relative', 'uniform'):
        raise ValueError('Unsupported credit_advantage')
    device = torch.device(device)
    world = dist.get_world_size() if distributed and dist.is_initialized() else 1
    rank = dist.get_rank() if world > 1 else 0
    states = _sampling_states(model, bank, micro_batch_size, sample_temp, device, autocast, rank, world)
    totals = defaultdict(float, recovered=0, searched=0, buffered=0,
                         still_failing=0, reduction=0., true=0, accepted_rows=0, advantage_sum=0.)
    params = list(model.parameters()); main = [p.grad for p in params]
    success = False
    try:
        for p in params:
            p.grad = None
        error = None
        try:
            for index, batch in enumerate(_microbatches(bank, micro_batch_size)):
                if index % world != rank:
                    continue
                batch = [tuple(value.to(device) if torch.is_tensor(value) else value for value in item)
                         for item in batch]
                with _replay_rng(states[index] if states is not None else None, device):
                    with autocast():
                        out = flush_recovery(model.reader, model.scorer, batch, args,
                            model.reader.cfg.chunk_size, device, norm_n=norm_n, sample_temp=sample_temp,
                            quest_acc=defaultdict(list) if args.quest_shadow else None)
                        diag = out[-1]
                        merge_counts(totals, diag.get('task_counts'))
                        rows, advantage = diag['accepted_rows'], diag['advantage_sum']
                        local_scale = rows/max(advantage, 1e-12) if args.credit_advantage == 'relative' and rows else 1.
                        credit = out[0]*(args.recovery_weight/local_scale)
                    if credit.requires_grad:
                        credit.backward()
                for key, value in diag.items():
                    if isinstance(value, (int, float)):
                        totals[key] += value
                for key, value in zip(('recovered', 'reduction', 'true', 'buffered', 'still_failing'), out[4:9]):
                    totals[key] += value
                del out, credit
                if progress_callback is not None:
                    progress_callback()
        except Exception as exc:
            error = exc
        _check_errors(error, world)
        normalizer = torch.tensor([totals['accepted_rows'], totals['advantage_sum']],
                                  dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(normalizer)
        rows, advantage = normalizer.tolist()
        scale = rows/max(advantage, 1e-12) if args.credit_advantage == 'relative' and rows else 1.
        for p, grad in zip(params, main):
            if p.grad is not None:
                p.grad.mul_(scale)
                if grad is not None:
                    p.grad.add_(grad)
            else:
                p.grad = grad
        bank.clear()
        success = True
    finally:
        if not success:
            for p, grad in zip(params, main):
                p.grad = grad
    return dict(totals)
