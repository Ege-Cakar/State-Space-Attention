"""Measure live tensor storage and CUDA allocator peaks; never infer cache shapes."""
from contextlib import contextmanager

import torch


def tensor_memory(named_tensors):
    """Report real dense allocations for an explicitly enumerated tensor mapping.

    Logical bytes sum every named view, including aliases. Storage bytes are the
    union of observable storage address ranges, including portions retained by
    views. A larger external owner allocation may be invisible to its wrappers.
    The caller must include every state tensor; this cannot detect omitted state.
    """
    tensors, storages = {}, {}
    for name, tensor in named_tensors.items():
        if not isinstance(name, str) or not name:
            raise ValueError('Each tensor needs a nonempty string name')
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'{name} must be a tensor; enumerate nested state explicitly')
        if tensor.device.type == 'meta' or tensor.layout != torch.strided:
            raise ValueError(f'{name} must have real dense storage')
        storage = tensor.untyped_storage()
        start = storage.data_ptr()
        storages.setdefault(str(tensor.device), set()).add((start, start+storage.nbytes()))
        tensors[name] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
            device=str(tensor.device), logical_bytes=tensor.numel()*tensor.element_size(),
            storage_bytes=storage.nbytes())
    storage_bytes = 0
    for ranges in storages.values():
        end = 0
        for start, stop in sorted(ranges):
            storage_bytes += max(0, stop-max(start, end))
            end = max(end, stop)
    return dict(logical_bytes=sum(t['logical_bytes'] for t in tensors.values()),
                storage_bytes=storage_bytes, tensors=tensors)


@contextmanager
def cuda_memory_phase(*, device):
    """Measure one caller-defined CUDA workload; yielded report fills on exit.

    Synchronizes and resets device-global PyTorch peak counters. Do not nest or
    overlap with other measured work. Run warmup separately. Statistics exclude
    non-PyTorch allocations and are not whole-device usage or pure workspace size.
    """
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('CUDA memory measurement requires a CUDA device')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; no GPU measurement was performed')
    device = torch.device('cuda', torch.cuda.current_device() if device.index is None else device.index)
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    report = dict(device=str(device), completed=False, baseline_allocated_bytes=before,
                  baseline_reserved_bytes=torch.cuda.memory_reserved(device))
    torch.cuda.reset_peak_memory_stats(device)
    body_completed = False
    try:
        yield report
        body_completed = True
    finally:
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
        report.update(completed=body_completed,
            end_allocated_bytes=torch.cuda.memory_allocated(device),
            end_reserved_bytes=torch.cuda.memory_reserved(device),
            peak_allocated_bytes=peak,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            peak_allocated_above_baseline_bytes=peak-before)
