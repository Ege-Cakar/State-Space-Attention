"""Exact realized-length bucketing preserves source examples and epoch RNG state."""
from collections import Counter
import importlib.util

import pytest
import torch

from needle_task.config import DataConfig
from needle_task.data import CharTokenizer, NeedleDataset
from needle_task.resume import loader_gen_state, set_loader_gen_state


def api():
    assert importlib.util.find_spec('needle_task.slm.thesis_batching'), 'Optional sampler missing'
    from needle_task.slm import thesis_batching
    return thesis_batching


def dataset():
    cfg = DataConfig(task='copy',train_examples=43,context_length=(16,28),needle_length=(2,4),
                     num_needles=1,max_seq_len=64,seed=81)
    return NeedleDataset(cfg,'train',CharTokenizer(cfg))


def signatures(loader):
    return [batch['input_ids'].tolist() for batch in loader]


def test_equal_length_loader_retains_every_example_without_padding():
    ds = dataset(); loader = api().make_equal_length_loader(ds,0,4,True,seed=3)
    expected = Counter(tuple(ds[i]['input_ids'].tolist()) for i in range(len(ds)))
    actual = Counter(tuple(row) for batch in signatures(loader) for row in batch)
    assert actual == expected
    batches = list(loader.batch_sampler)
    assert sorted(i for batch in batches for i in batch) == list(range(len(ds)))
    assert all(1 <= len(batch) <= 4 and len({len(ds[i]['input_ids']) for i in batch}) == 1 for batch in batches)
    occupancy = loader.batch_sampler.occupancy()
    assert occupancy['examples'] == len(ds) and occupancy['batches'] == len(loader)
    assert occupancy['padding_tokens'] == 0 and sum(occupancy['batch_size_counts'].values()) == len(loader)
    assert occupancy['mean_batch_size'] == len(ds)/len(loader)


def test_original_resume_helpers_reproduce_next_epoch_order_exactly():
    ds = dataset(); loader = api().make_equal_length_loader(ds,0,4,True,seed=9)
    first = signatures(loader); saved = loader_gen_state(loader)
    expected = signatures(loader)
    restored = api().make_equal_length_loader(dataset(),0,4,True,seed=9)
    set_loader_gen_state(restored,saved)
    assert expected == signatures(restored) and first != expected
    assert restored.generator is restored.batch_sampler.generator


def test_refresh_recomputes_realized_lengths_and_reproduces_resumed_fresh_epoch():
    ds = dataset(); loader = api().make_equal_length_loader(ds,0,4,True,seed=12)
    before = loader.batch_sampler.occupancy(); saved = loader_gen_state(loader)
    ds.refresh(2)
    lengths = Counter(len(ds[i]['input_ids']) for i in range(len(ds)))
    after = loader.batch_sampler.occupancy()
    assert after['length_counts'] == dict(sorted(lengths.items())) and after != before
    other = dataset(); other.refresh(2)
    restored = api().make_equal_length_loader(other,0,4,True,seed=12)
    set_loader_gen_state(restored,saved)
    assert signatures(loader) == signatures(restored)


def test_index_and_occupancy_queries_do_not_advance_rng():
    generator = torch.Generator().manual_seed(3)
    loader = api().make_equal_length_loader(dataset(),0,4,False,generator=generator)
    before,global_before = generator.get_state(),torch.get_rng_state()
    assert len(loader) == loader.batch_sampler.occupancy()['batches']
    assert torch.equal(generator.get_state(),before) and torch.equal(torch.get_rng_state(),global_before)
    assert signatures(loader) == signatures(loader)


@pytest.mark.parametrize('batch_size',[0,65,True,1.5])
def test_batch_size_must_be_explicit_positive_integer_at_most64(batch_size):
    with pytest.raises(ValueError,match='batch'):
        api().make_equal_length_loader(dataset(),0,batch_size,True,seed=0)


def test_existing_generator_is_not_reseeded_and_ambiguous_seed_is_rejected():
    generator = torch.Generator().manual_seed(51); before = generator.get_state()
    loader = api().make_equal_length_loader(dataset(),0,4,True,generator=generator)
    assert torch.equal(before,loader.generator.get_state())
    with pytest.raises(ValueError,match='exactly one'):
        api().make_equal_length_loader(dataset(),0,4,True,seed=2,generator=generator)


def test_atomic_mqar_independent_targets_and_metadata_match_original_collation():
    from needle_task.data import collate_examples
    cfg = DataConfig(task='mqar',mqar_protocol='zoology',mqar_vocab_size=128,
                     context_length=32,mqar_pairs=4,train_examples=17,val_examples=3)
    ds = NeedleDataset(cfg,'train',CharTokenizer(cfg))
    loader = api().make_equal_length_loader(ds,0,4,False,seed=4)
    indices = list(loader.batch_sampler)
    for chosen,batch in zip(indices,loader):
        expected = collate_examples([ds[i] for i in chosen],0)
        for key in expected:
            if isinstance(expected[key],torch.Tensor):
                assert torch.equal(batch[key],expected[key])
            else:
                assert batch[key] == expected[key]
    assert loader.batch_sampler.occupancy()['length_counts'] == {32:len(ds)}


def test_unknown_dataset_subclasses_cannot_silently_lose_their_batch_contract():
    class AlternateDataset(NeedleDataset):
        pass
    ds = dataset(); other = AlternateDataset(ds.cfg,ds.split,ds.tokenizer)
    with pytest.raises(ValueError,match='original NeedleDataset'):
        api().make_equal_length_loader(other,0,4,True,seed=4)
