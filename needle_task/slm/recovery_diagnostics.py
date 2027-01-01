"""Task metadata and counters only; never passed to the reader, scorer, or search."""
from collections import Counter

import torch
import torch.distributed as dist

from .data import file_hash
from .prepare import _jsonl


def load_task_names(corpus, cfg):
    enabled = cfg['protocol'].get('task_recovery_diagnostics', False)
    if type(enabled) is not bool:
        raise ValueError('Task recovery diagnostics must be an explicit boolean')
    if not enabled:
        return None
    initialization=cfg['protocol'].get('initialization')
    equal_pilot=(initialization=='completed_pretrain_equal_recovery_v1' and cfg['stage']=='finetune'
        and cfg['family']=='multitask' and cfg['protocol'].get('family_recovery_quota') is True)
    from .scorer_retrofit import is_retrofit  # the Transformer scorer retrofit and its continuation: the equal pilot's quota
    equal_pilot = equal_pilot or (is_retrofit(cfg) and cfg['stage']=='finetune'
        and cfg['family']=='multitask' and cfg['protocol'].get('family_recovery_quota') is True)
    if (cfg['model']['architecture'] != 'ssa' or (not equal_pilot and initialization !=
            'completed_finetune_staged_refinement_v1')):
        raise ValueError('Task recovery diagnostics require explicit staged SSA refinement')
    info = corpus.manifest['records']; path = corpus.root/info['path']
    if path.stat().st_size != info['bytes'] or file_hash(path) != info['sha256']:
        raise ValueError('Task recovery metadata size/hash mismatch')
    tasks = [row.get('task') for row in _jsonl(path)]
    if (len(tasks) != corpus.manifest['examples'] or any(not isinstance(t, str) for t in tasks)
            or set(tasks) != set(cfg['protocol']['tasks'])):
        raise ValueError('Task recovery metadata coverage/count mismatch')
    return tasks


def tag_item(item, tasks, index, selected):
    if tasks is None:
        return item
    task = tasks[index % len(tasks)]
    selected[task] = selected.get(task, 0)+1
    return (*item, [task])


def buffer_tasks(bank):
    if not any(len(item) == 6 for item in bank):
        return None
    if any(len(item) != 6 or len(item[5]) != item[0].size(0) for item in bank):
        raise ValueError('Recovery task metadata must follow every buffered row')
    return [task for item in bank for task in item[5]]


def flush_counts(tasks, events):
    buffered = Counter(tasks)
    recovered = Counter(tasks[b] for b in {b for b, _, _ in events.get('accepted', [])})
    return {task: dict(buffered=count, recovered=recovered[task]) for task, count in buffered.items()}


def merge_counts(totals, addition):
    if addition is not None:
        output = totals.setdefault('task_counts', {})
        for task, row in addition.items():
            target = output.setdefault(task, dict(buffered=0, recovered=0))
            for key in target:
                target[key] += row[key]


def reduce_counts(tasks, selected, recovered, device):
    values = torch.tensor([[selected.get(task, 0), recovered.get(task, {}).get('buffered', 0),
                            recovered.get(task, {}).get('recovered', 0)] for task in tasks],
                          dtype=torch.int64, device=device)
    if dist.is_initialized():
        dist.all_reduce(values)
    return {task: dict(zip(('selected', 'buffered', 'recovered'), row))
            for task, row in zip(tasks, values.tolist())}
