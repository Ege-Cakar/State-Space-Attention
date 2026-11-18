"""Optional exact-length batching for the existing deterministic NeedleDataset.

No run selects this automatically. Grouping changes minibatch composition and can
increase optimizer steps; occupancy must be inspected before selecting a recipe.
"""
from collections import Counter, defaultdict
from functools import partial

import torch
from torch.utils.data import DataLoader, Sampler

from ..data import NeedleDataset, collate_examples


class EqualLengthBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, *, shuffle, generator):
        # PairedQueryDataset has a different batch contract; do not break its pairs.
        if type(dataset) is not NeedleDataset:
            raise ValueError('Equal-length batching currently supports the original NeedleDataset only')
        if type(batch_size) is not int or not 1 <= batch_size <= 64:
            raise ValueError('Maximum batch size must be an integer in [1,64]')
        if type(shuffle) is not bool or not isinstance(generator,torch.Generator) or generator.device.type != 'cpu':
            raise ValueError('Require explicit shuffle policy and a CPU torch.Generator')
        self.dataset,self.batch_size,self.shuffle,self.generator = dataset,batch_size,shuffle,generator
        self._stamp = None
        self._buckets = {}

    def _index(self):
        # Original __getitem__ is deterministic in frozen cfg + seed + index;
        # refresh(epoch) updates seed (and rebuilds atomic MQAR). No global RNG used.
        stamp = (self.dataset.cfg,self.dataset.seed,len(self.dataset))
        if stamp != self._stamp:
            buckets = defaultdict(list)
            for index in range(len(self.dataset)):
                item = self.dataset[index]; ids = item['input_ids']
                if ids.ndim != 1 or not len(ids):
                    raise ValueError('Require nonempty one-dimensional original token sequences')
                buckets[len(ids)].append(index)
            self._buckets = dict(sorted(buckets.items()))
            self._stamp = stamp
        return self._buckets

    def __len__(self):
        return sum((len(ids)+self.batch_size-1)//self.batch_size for ids in self._index().values())

    def __iter__(self):
        batches = []
        for ids in self._index().values():
            if self.shuffle:
                ids = [ids[i] for i in torch.randperm(len(ids),generator=self.generator).tolist()]
            batches.extend(ids[start:start+self.batch_size] for start in range(0,len(ids),self.batch_size))
        order = torch.randperm(len(batches),generator=self.generator).tolist() if self.shuffle else range(len(batches))
        yield from (batches[i] for i in order)

    def occupancy(self):
        """Exact current-epoch counts without consuming shuffle/global RNG."""
        buckets = self._index(); sizes = Counter()
        for ids in buckets.values():
            full,remainder = divmod(len(ids),self.batch_size)
            sizes[self.batch_size] += full
            if remainder:
                sizes[remainder] += 1
        sizes = {k:v for k,v in sorted(sizes.items()) if v}
        examples,batches = len(self.dataset),sum(sizes.values())
        return dict(examples=examples,batches=batches,max_batch_size=self.batch_size,
            length_counts={length:len(ids) for length,ids in buckets.items()},batch_size_counts=sizes,
            mean_batch_size=examples/batches if batches else 0.,
            example_capacity_utilization=examples/(batches*self.batch_size) if batches else 0.,
            tokens=sum(length*len(ids) for length,ids in buckets.items()),padding_tokens=0)


def _collate_equal(items, *, pad_id):
    if len({len(item['input_ids']) for item in items}) != 1:
        raise ValueError('Dataset lengths changed after bucketing; refresh only between epochs')
    return collate_examples(items,pad_id)


def make_equal_length_loader(dataset, pad_id, batch_size, shuffle, seed=None, *, generator=None):
    """make_loader-compatible opt-in; pass either seed or an existing generator.

    All examples, including partial buckets, are retained exactly once. The same
    generator drives DataLoader base seeds and both shuffle levels, so the existing
    loader_gen_state/set_loader_gen_state epoch-boundary resume helpers work.
    Dataset generation is unchanged and no example is cached, cut, or duplicated.
    """
    if (seed is None) == (generator is None):
        raise ValueError('Provide exactly one of seed or an existing generator')
    if generator is None:
        if type(seed) is not int:
            raise ValueError('Seed must be an integer')
        generator = torch.Generator().manual_seed(seed)
    sampler = EqualLengthBatchSampler(dataset,batch_size,shuffle=shuffle,generator=generator)
    return DataLoader(dataset,batch_sampler=sampler,generator=generator,
                      collate_fn=partial(_collate_equal,pad_id=pad_id))
