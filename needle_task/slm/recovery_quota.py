"""Strict equal-family recovery reservations; absent named tasks leave slots unspent."""
from collections import Counter
import math

# Preserve the existing task registry order, never iteration order of a set.
RULER_TASKS = ('niah_single_1', 'niah_single_2', 'niah_single_3',
    'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3', 'niah_multivalue',
    'niah_multiquery', 'vt', 'cwe', 'fwe', 'qa_1', 'qa_2')
BASE_TASKS = ('mkvt', 'mqar', 'khop')


def task_family(task):
    if task in ('cued_recall','selective_memory'):return 'mkvt'  # Cued retrieval shares the two-row retrieval-family reservation.
    if task in BASE_TASKS:return task
    if task in RULER_TASKS:return 'ruler'
    raise ValueError(f'Unknown recovery task: {task!r}')


def reserved_recovery_counts(hard_steps):
    """Reservations for the next update, indexed by completed hard updates.

    Two per base task and two distinct named RULER tasks; every 13 updates gives
    each RULER task two slots. No carry, borrowing or transfer across tasks.
    """
    if type(hard_steps) is not int or hard_steps < 0:
        raise ValueError('Expected a nonnegative completed-hard-update counter')
    counts = dict.fromkeys(BASE_TASKS, 2)
    counts.update(dict.fromkeys(RULER_TASKS, 0))
    for slot in (2*hard_steps, 2*hard_steps+1):
        counts[RULER_TASKS[slot % len(RULER_TASKS)]] = 1
    return counts


def _row_tasks(indices, tasks):
    indices = list(indices)
    if (any(type(i) is not int or i < 0 for i in indices) or len(indices) != len(set(indices))):
        raise ValueError('Expected unique nonnegative global row indices')
    try:
        names = {i: ('mkvt' if tasks[i] in ('cued_recall','selective_memory') else tasks[i]) for i in indices}
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError('Missing recovery task metadata') from error
    if any(name not in BASE_TASKS+RULER_TASKS for name in names.values()):
        raise ValueError('Unknown recovery task')
    return names


def select_recovery_rows(eligible, cap, *, tasks, hard_steps):
    """Choose highest-loss eligible rows within this update's named reservations."""
    if type(cap) is not int or cap != 8:
        raise ValueError('Equal-family recovery requires the existing eight-row cap')
    reserved = reserved_recovery_counts(hard_steps)
    rows = list(eligible); names = _row_tasks((i for i, _ in rows), tasks)
    if any(type(loss) not in (int, float) or not math.isfinite(loss) for _, loss in rows):
        raise ValueError('Recovery losses must be finite numbers')
    selected, counts = set(), Counter()
    for i, _ in sorted(rows, key=lambda row: (-row[1], row[0])):
        task = names[i]
        if counts[task] < reserved[task]:
            selected.add(i); counts[task] += 1
    return selected


def recovery_allocation(selected, *, tasks, hard_steps):
    """Global counts, to log once per update; unspent slots are never reassigned."""
    reserved = reserved_recovery_counts(hard_steps)
    used = Counter(_row_tasks(selected, tasks).values())
    if any(used[task] > budget for task, budget in reserved.items()):
        raise ValueError('Selected recovery rows exceed a named task reservation')
    return {task: dict(reserved=budget, selected=used[task], unspent=budget-used[task])
            for task, budget in reserved.items()}
