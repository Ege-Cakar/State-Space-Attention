"""Training-only MKVT supervision; ordinary autoregressive inference is unchanged."""
import hashlib
import math
import re

import torch
from torch import nn
import torch.nn.functional as F


def source_targets(batch, trigger, device):
    """Match names using only the input prefix; positions are character/token indices."""
    positions, labels = [], []
    for sequence, start in zip(batch['sequences'], batch['answer_starts']):
        prefix = sequence[:start]
        query = re.search(r'\?([a-z]{3})=$', prefix)
        if query is None:
            raise ValueError('Auxiliary matching requires a three-character name query')
        bindings = [m for m in re.finditer(r'VAR ([a-z]{3}) = ([0-9]{2}) \. ', prefix[:query.start()])
                    if m[1].startswith(trigger)]
        matches = [i for i, m in enumerate(bindings) if m[1] == query[1]]
        if len(matches) != 1:
            raise ValueError('Auxiliary matching needs exactly one corresponding eligible binding')
        positions.append([m.end(1) - 1 for m in bindings])
        labels.append(matches[0])
    keys = torch.full((len(positions), max(map(len, positions))), -1, device=device, dtype=torch.long)
    for i, row in enumerate(positions):
        keys[i, :len(row)] = torch.tensor(row, device=device)
    return keys, torch.tensor(labels, device=device)


class MKVTAuxiliary(nn.Module):
    def __init__(self, d_model, vocab_size, dim=128, trigger='a'):
        super().__init__()
        self.trigger = trigger
        # Every suite arm has the same heads, without shifting backbone/data/dropout RNG.
        with torch.random.fork_rng(devices=[]):
            self.query = nn.Linear(d_model, dim, bias=False)
            self.key = nn.Linear(d_model, dim, bias=False)
            self.second = nn.Linear(d_model, vocab_size, bias=False)
            for parameter in self.parameters():
                nn.init.normal_(parameter, std=.02)

    def loss(self, hidden, batch, source_weight, second_weight):
        rows = torch.arange(hidden.size(0), device=hidden.device)
        starts = torch.tensor(batch['answer_starts'], device=hidden.device)
        query = hidden[rows, starts - 1]  # Before either answer digit is visible.
        total, metrics = hidden.new_zeros(()), {}
        if source_weight:
            positions, targets = source_targets(batch, self.trigger, hidden.device)
            keys = hidden[rows[:, None], positions.clamp_min(0)]
            scores = (self.query(query)[:, None] * self.key(keys)).sum(-1) / math.sqrt(self.key.out_features)
            scores = scores.masked_fill(positions < 0, -torch.inf)
            ce = F.cross_entropy(scores, targets)
            total = total + source_weight * ce
            metrics.update(source_loss=ce.detach(), source_acc=(scores.argmax(-1) == targets).float().mean())
        if second_weight:
            scores = self.second(query)
            targets = batch['input_ids'].to(hidden.device)[rows, starts + 1]
            ce = F.cross_entropy(scores, targets)
            total = total + second_weight * ce
            metrics.update(second_loss=ce.detach(), second_acc=(scores.argmax(-1) == targets).float().mean())
        return total, metrics


def build_auxiliary(args, model):
    if not args.mkvt_auxiliary:
        return None
    auxiliary = MKVTAuxiliary(model.cfg.d_model, model.cfg.vocab_size, args.mkvt_aux_dim, args.trigger_token)
    args.auxiliary_parameters = sum(p.numel() for p in auxiliary.parameters())
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode()); digest.update(parameter.detach().cpu().numpy().tobytes())
    args.initial_backbone_sha256 = digest.hexdigest()
    print(f'auxiliary_parameters={args.auxiliary_parameters} initial_backbone_sha256={args.initial_backbone_sha256}')
    return auxiliary.to(next(model.parameters()).device)


def validate_auxiliary(args, checkpoint=None):
    weights = (args.mkvt_source_weight, args.mkvt_second_weight)
    if any(not math.isfinite(w) or w < 0 for w in weights) or args.mkvt_aux_dim < 1:
        raise ValueError('Auxiliary weights must be finite/nonnegative and dimension positive')
    if any(weights) and not args.mkvt_auxiliary:
        raise ValueError('Auxiliary losses require --mkvt-auxiliary')
    if args.mkvt_auxiliary and (args.model_factory != 'needle_task.model:build_model'
            or args.task != 'lm_vt' or args.mkvt_tokenization != 'legacy'
            or args.chain_length != '1' or args.alias_query != 'name'
            or args.key_length != 3 or args.value_length != 2 or args.query_predictability != 1):
        raise ValueError('Auxiliary heads require the dense Transformer and original character MKVT')
    if checkpoint is not None:
        for key, default in (('mkvt_auxiliary', False), ('mkvt_aux_dim', 128),
                             ('mkvt_source_weight', 0.), ('mkvt_second_weight', 0.)):
            if getattr(args, key) != checkpoint['args'].get(key, default):
                raise ValueError(f'{key} differs from the resume checkpoint; use a new run identity')
