"""Strict configuration and phase accounting; scientific settings live in run JSON."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math


HOLA_COMMIT = '7135e2291f18de17c10b59206641bd093efaac78'
HOLA_STATE_BYTES = 57_336_192


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class Schedule:
    total_tokens: int | None
    max_steps: int | None
    global_batch_tokens: int
    soft_fraction: float

    def __post_init__(self):
        if (self.total_tokens is None) == (self.max_steps is None):
            raise ValueError('Specify exactly one budget: total_tokens (LM) or max_steps (fine-tuning)')
        if type(self.limit) is not int or type(self.global_batch_tokens) is not int:
            raise ValueError('Budgets must be integer counts')
        if self.limit <= 0 or self.global_batch_tokens <= 0 or not 0 <= self.soft_fraction < 1:
            raise ValueError('Budgets must be positive and soft_fraction must be in [0, 1)')
        if (Fraction(str(self.soft_fraction)) * self.limit).denominator != 1:
            raise ValueError('Budget must make the requested soft/hard split exact')

    @property
    def limit(self):
        return self.total_tokens if self.total_tokens is not None else self.max_steps

    @property
    def soft_end(self):
        return int(Fraction(str(self.soft_fraction)) * self.limit)

    @property
    def steps(self):
        return (self.max_steps if self.max_steps is not None else
                math.ceil(self.soft_end / self.global_batch_tokens) +
                math.ceil((self.limit - self.soft_end) / self.global_batch_tokens))

    def phase(self, progress):
        if not 0 <= progress <= self.limit:
            raise ValueError('Progress outside the training budget')
        return ('soft', progress / self.soft_end) if progress < self.soft_end else ('hard', None)

    def next_tokens(self, consumed):
        if self.total_tokens is None or not 0 <= consumed < self.total_tokens:
            raise ValueError('No remaining LM token budget')
        end = self.soft_end if consumed < self.soft_end else self.total_tokens
        return min(self.global_batch_tokens, end - consumed)

    def input_endpoints(self, total_input, soft_input):
        """Pack each phase independently at the unchanged input-token capacity."""
        if not 0 <= soft_input < total_input:
            raise ValueError('Invalid soft/final input boundaries')
        result = []
        for start, stop in ((0, soft_input), (soft_input, total_input)):
            if start == stop:
                continue
            ends = [*range(start+self.global_batch_tokens, stop, self.global_batch_tokens), stop]
            if len(ends) > 1 and ends[-1]-ends[-2] == 1:
                ends[-2] -= 1  # A lone final token has no causal prediction target.
            if any(b-a < 2 for a,b in zip([start,*ends], ends)):
                raise ValueError('Input capacity/phase cannot provide a causal target in every update')
            result.extend(ends)
        return tuple(result)
