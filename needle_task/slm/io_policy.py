"""Audited I/O-only overrides and append-only live observations, separate from run state."""
import copy
import json
from pathlib import Path
import uuid

from .config import fingerprint
from .data import atomic_json


def resolve_policy(path, cfg, output, source, checkpoint):
    policy = json.loads(Path(path).read_text())
    fields = {'checkpoint_every', 'metrics_every', 'retain_every', 'output',
              'config_identity', 'source_sha256', 'previous_source'}
    if set(policy) != fields or any(type(policy[k]) is not int or policy[k] < 1
                                    for k in ('checkpoint_every', 'metrics_every', 'retain_every')):
        raise ValueError('Invalid I/O policy')
    if (Path(policy['output']).resolve() != Path(output).resolve()
            or policy['config_identity'] != fingerprint(cfg)):
        raise ValueError('I/O policy output or config differs')
    if policy['source_sha256'] != fingerprint(source):
        raise ValueError('I/O policy source differs')
    previous = policy['previous_source']
    if previous is not None:
        allowed = {'needle_task/slm/train.py', 'needle_task/slm/tracking.py',
                   'needle_task/slm/io_policy.py'}
        changed = {p for p in previous['files'].keys() | source['files'].keys()
                   if previous['files'].get(p) != source['files'].get(p)}
        if not changed <= allowed or any(previous[k] != source[k] for k in source if k != 'files'):
            raise ValueError('Resume migration exceeds operational source changes')
    identity_source = source
    if checkpoint:
        provenance = checkpoint['provenance']
        if provenance['source'] not in (source, previous):
            raise ValueError('Checkpoint source is outside the explicit I/O migration')
        identity_source = provenance.get('identity_source', provenance['source'])
        if identity_source not in (source, previous):
            raise ValueError('Checkpoint identity source differs')
    return policy, identity_source


class Observations:
    """Canonical rows require a checkpoint; live rows retain their allocation identity."""
    def __init__(self, output, history):
        self.path = Path(output)/'tracking/observations.json'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events = json.loads(self.path.read_text()) if self.path.exists() else copy.deepcopy(history)
        committed = [row for row in self.events if 'step' in row]
        if committed != history[:len(committed)]:
            raise ValueError('Published checkpoint history conflicts with the resume checkpoint')
        self.committed = len(committed)
        self.attempt = uuid.uuid4().hex
        self.commit(history)

    def commit(self, history):
        self.events.extend(copy.deepcopy(history[self.committed:]))
        self.committed = len(history)
        atomic_json(self.path, self.events)

    def observe(self, row, *, checkpoint_step):
        self.events.append({**{'live/'+key: value for key, value in row.items()},
                            'live/attempt': self.attempt, 'live/checkpoint_step': checkpoint_step})
        atomic_json(self.path, self.events)
