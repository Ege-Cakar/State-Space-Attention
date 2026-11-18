"""Atomic MQAR distribution from Zoology, with independent inputs and answer targets.

Reference: HazyResearch/zoology, commit 1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb,
zoology/data/multiquery_ar.py (single pass). Sampling order matches the released
generator without allocating its examples-by-vocabulary tiled arrays.
Adapted from Apache-2.0-licensed Zoology; license in licenses/Zoology-Apache-2.0.txt.
Changes: local RNGs, single-pass layout, separate targets and masks, compact allocation.
"""
import numpy as np
import torch


def atomic_mqar(cfg):
    return cfg.task == "mqar" and getattr(cfg, "mqar_protocol", "character") == "zoology"


def generate_mqar(vocab_size, num_examples, length, pairs, seed, power=.01,
                  random_filler=False):
    if length < 4 or length % 2 or vocab_size <= length or not 1 <= pairs <= length // 4:
        raise ValueError("MQAR requires even length >=4, vocabulary > length, and 1 <= pairs <= length/4")
    if num_examples < 0 or not np.isfinite(power) or power <= 0:
        raise ValueError("MQAR needs nonnegative example count and finite positive power")
    rng = np.random.RandomState(seed)
    keys = np.array([rng.choice(np.arange(1, vocab_size // 2), pairs, replace=False)
                     for _ in range(num_examples)], dtype=np.int64).reshape(num_examples, pairs)
    values = np.array([rng.choice(np.arange(vocab_size // 2, vocab_size), pairs, replace=False)
                       for _ in range(num_examples)], dtype=np.int64).reshape(num_examples, pairs)
    space = (length - 2 * pairs) // 2
    probabilities = power * np.arange(1, space + 1) ** (power - 1)
    probabilities /= probabilities.sum()
    slots = np.array([rng.choice(np.arange(space), pairs, replace=False, p=probabilities)
                      for _ in range(num_examples)], dtype=np.int64).reshape(num_examples, pairs)
    queries = 2 * pairs + 2 * slots
    inputs = np.zeros((num_examples, length), dtype=np.int64)
    inputs[:, :2*pairs:2], inputs[:, 1:2*pairs:2] = keys, values
    np.put_along_axis(inputs, queries, keys, axis=1)
    inputs = torch.from_numpy(inputs)
    if random_filler:
        randoms = torch.randint(vocab_size, inputs.shape, generator=torch.Generator().manual_seed(seed))
        inputs = torch.where(inputs == 0, randoms, inputs)
    targets = inputs.clone()
    queries, values = torch.from_numpy(queries), torch.from_numpy(values)
    targets.scatter_(1, queries + 1, values)
    mask = torch.zeros_like(inputs, dtype=torch.bool).scatter_(1, queries + 1, True)
    return inputs, targets, mask, queries


def query_evaluation(dataset, examples, device, forward, stats=None, batch_size=16):
    """All single-token query predictions, without feeding any answer back as context.

    A causal full-sequence forward equals separate greedy reads at each query prefix.
    `forward(ids, items)` permits the same learned or oracle memory policy as evaluation.
    """
    from .data import collate_examples
    from .train import answer_counts
    correct = total = 0
    with torch.no_grad():
        for start in range(0, min(examples, len(dataset)), batch_size):
            items = [dataset[i] for i in range(start, min(start + batch_size, examples, len(dataset)))]
            batch = collate_examples(items, dataset.tokenizer.pad_id)
            ids, targets, mask = [batch[k].to(device) for k in ("input_ids", "target_ids", "answer_mask")]
            tc, tn, ec, en = answer_counts(forward(ids, items), targets, mask)
            correct += ec; total += en
            if stats is not None:
                for key, value in (("pos_hit", tc), ("pos_n", tn), ("live_hit", tc), ("live_n", tn)):
                    stats[key] = stats.get(key, 0) + value
    return correct / max(total, 1)
