"""Separate answer/text means without changing answer masks or recovery credit."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import file_hash
from .prepare import RULER_TASKS, _jsonl


def validate_context_loss(cfg):
    value = cfg['protocol'].get('context_language_loss')
    if value is None:
        return
    if cfg['stage'] != 'finetune' or cfg['protocol'].get('loss_reduction') != 'global_example_mean':
        raise ValueError('Context language loss requires example-mean fine-tuning')
    if not isinstance(value, dict) or set(value) != {'weight', 'tasks', 'reduction'}:
        raise ValueError('Context language loss needs explicit weight, tasks and reduction')
    weight, tasks = value['weight'], value['tasks']
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError('Context language weight must be finite and nonnegative')
    declared = cfg['protocol'].get('tasks', [cfg['family']])
    expected = set(declared) & {'mkvt', *RULER_TASKS}
    if (not isinstance(tasks, list) or not tasks or any(not isinstance(t, str) for t in tasks)
            or len(set(tasks)) != len(tasks) or set(tasks) != expected
            or value['reduction'] != 'global_example_mean'):
        raise ValueError('Context language tasks must exactly name the declared text tasks')


def context_task_flags(corpus, cfg):
    """Stream hash-verified metadata; retain one boolean per immutable example."""
    info = corpus.manifest.get('records')
    if not isinstance(info, dict):
        raise ValueError('Context language loss requires task records metadata')
    path = corpus.root / info['path']
    if path.stat().st_size != info['bytes'] or file_hash(path) != info['sha256']:
        raise ValueError('Context language task records size/hash mismatch')
    declared = set(cfg['protocol'].get('tasks', [cfg['family']]))
    enabled = set(cfg['protocol']['context_language_loss']['tasks'])
    flags = np.zeros(corpus.manifest['examples'], dtype=bool)
    seen, count = set(), 0
    for row in _jsonl(path):
        task = row.get('task')
        if not isinstance(task, str) or task not in declared or count == len(flags):
            raise ValueError('Context language task metadata has invalid coverage/count')
        seen.add(task); flags[count] = task in enabled; count += 1
    if count != len(flags) or seen != declared:
        raise ValueError('Context language task metadata has invalid coverage/count')
    return flags


def mixed_cross_entropy(logits, ids, labels, input_mask, eligible, *, global_rows):
    """One CE graph; each eligible context mean has coefficient 1/global_rows."""
    answers = labels[:, 1:]
    text = (answers == -100) & input_mask[:, 1:].bool() & eligible[:, None]
    targets = torch.where(text, ids[:, 1:], answers)
    losses = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
        targets.reshape(-1), reduction='none', ignore_index=-100).reshape_as(targets)
    context = ((losses * text).sum(1) / text.sum(1).clamp_min(1)).sum() / global_rows
    return losses.masked_fill(answers == -100, 0), context, int(text.sum().item())
