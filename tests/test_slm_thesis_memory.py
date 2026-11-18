import json

import pytest
import torch

from needle_task.slm.thesis_memory import cuda_memory_phase, tensor_memory
from needle_task.slm.thesis_streaming import StreamingTransformer
from needle_task.transformer import TransformerConfig, TransformerLM


def test_views_report_retained_allocation_and_deduplicate_aliases():
    base = torch.zeros(100, dtype=torch.float32)
    small = base[:2]
    measured = tensor_memory({'first': small, 'alias': small, 'other_view': base[5:8]})
    assert measured['logical_bytes'] == 28
    assert measured['storage_bytes'] == 400
    assert measured['tensors']['first']['logical_bytes'] == 8
    assert measured['tensors']['first']['storage_bytes'] == 400
    json.dumps(measured)


def test_real_dtypes_and_independent_allocations_are_counted():
    tensors = {'state': torch.zeros(7, dtype=torch.float32),
               'kv': torch.zeros(3, dtype=torch.bfloat16),
               'positions': torch.arange(4), 'empty': torch.empty(0)}
    measured = tensor_memory(tensors)
    assert measured['storage_bytes'] == measured['logical_bytes'] == 66
    assert measured['tensors']['state']['dtype'] == 'torch.float32'
    assert measured['tensors']['positions']['shape'] == [4]
    assert tensor_memory({})['storage_bytes'] == 0


def test_external_alias_ranges_are_order_independent_and_counted_once():
    buffer = bytearray(400)
    full = torch.frombuffer(buffer, dtype=torch.float32)
    short = torch.frombuffer(buffer, dtype=torch.float32, count=2)
    assert tensor_memory({'full': full, 'short': short})['storage_bytes'] == 400
    assert tensor_memory({'short': short, 'full': full})['storage_bytes'] == 400
    first = torch.frombuffer(buffer, dtype=torch.float32, count=60)
    second = torch.frombuffer(buffer, dtype=torch.float32, count=60, offset=160)
    assert tensor_memory({'first': first, 'second': second})['storage_bytes'] == 400


@pytest.mark.parametrize('tensors', [
    {'cache': None}, {'': torch.empty(0)},
    {'meta': torch.empty(3, device='meta')},
])
def test_unsupported_or_unallocated_state_is_not_silently_omitted(tensors):
    with pytest.raises((TypeError, ValueError)):
        tensor_memory(tensors)


def test_sparse_storage_requires_an_explicit_adapter():
    with torch.sparse.check_sparse_tensor_invariants():
        sparse = torch.sparse_coo_tensor([[0]], [1.], (3,), check_invariants=True)
    with pytest.raises(ValueError, match='dense'):
        tensor_memory({'sparse': sparse})


def test_cpu_cache_measurement_distinguishes_bounded_storage_from_full_growth():
    model = TransformerLM(TransformerConfig(vocab_size=19, d_model=16, n_heads=2,
        n_layers=2, d_ff=32, max_seq_len=64, dropout=0.)).eval()
    sizes = {}
    for policy in ('full', 'tova', 'swa_sinks'):
        adapter = StreamingTransformer(model, policy=policy,
            capacity=4 if policy == 'tova' else None,
            window=3 if policy == 'swa_sinks' else None,
            sinks=1 if policy == 'swa_sinks' else None,
            tie_break='evict_low_index', prefill_convention='streaming')
        cache = adapter.new_cache()
        sizes[policy] = []
        for step in range(16):
            adapter.step(torch.tensor([step % 19]), cache)
            if step in (7, 15):
                tensors = {f'{i}.{name}': getattr(layer, name)
                           for i, layer in enumerate(cache.layers)
                           for name in ('key', 'value', 'positions')}
                measured = tensor_memory(tensors)
                assert measured['storage_bytes'] == adapter.cache_bytes(cache)['storage_bytes']
                sizes[policy].append(measured['storage_bytes'])
    assert sizes['tova'] == sizes['swa_sinks'] == [1088, 1088]
    assert sizes['full'] == [2176, 4352]


def test_cuda_phase_rejects_cpu_before_executing_body():
    with pytest.raises(ValueError, match='CUDA'):
        with cuda_memory_phase(device='cpu'):
            pytest.fail('CPU measurement must not be labeled CUDA memory')
