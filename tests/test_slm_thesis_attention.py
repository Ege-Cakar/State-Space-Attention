"""Equation-level checks; no language-model quality or efficiency claims."""
import importlib

import pytest
import torch


@pytest.fixture
def attention():
    name = 'needle_task.slm.thesis_attention'
    assert importlib.util.find_spec(name) is not None, 'attention primitives are not implemented'
    return importlib.import_module(name)


def test_tova_uses_current_head_mean_and_returns_cache_slots(attention):
    # Headwise choices disagree; the shared per-layer mean must decide.
    probabilities = torch.tensor([[[.8, .1, .1], [.0, .45, .55]]])
    keep = attention.tova_keep_indices(probabilities, 2,
        protected=torch.zeros(1, 3, dtype=torch.bool), tie_break='evict_low_index')
    assert keep.tolist() == [[0, 2]]
    cache = torch.tensor([[[[10.], [20.], [30.]], [[40.], [50.], [60.]]]])
    assert cache.gather(2, keep[:, None, :, None].expand(1, 2, 2, 1)).flatten().tolist() == [10, 30, 40, 60]


@pytest.mark.parametrize('tie,expected', [('evict_low_index', [[1, 2]]), ('evict_high_index', [[0, 1]])])
def test_tova_ties_and_protection_are_explicit(attention, tie, expected):
    p = torch.full((1, 2, 3), 1 / 3)
    protected = torch.zeros(1, 3, dtype=torch.bool)
    assert attention.tova_keep_indices(p, 2, protected=protected, tie_break=tie).tolist() == expected
    protected[0, 0] = True
    assert attention.tova_keep_indices(p, 1, protected=protected, tie_break=tie).tolist() == [[0]]
    protected[0, 1] = True
    with pytest.raises(ValueError, match='protected'):
        attention.tova_keep_indices(p, 1, protected=protected, tie_break=tie)


def test_tova_no_overflow_keeps_every_slot(attention):
    p = torch.tensor([[[.1, .9]]])
    assert attention.tova_keep_indices(p, 9, protected=torch.zeros(1, 2, dtype=torch.bool),
        tie_break='evict_low_index').tolist() == [[0, 1]]


def test_next_use_is_strictly_after_current_event_and_returns_resident_slots(attention):
    trace = torch.zeros(5, 8, dtype=torch.bool)
    trace[1, 5] = True  # Current-event use must not protect slot 0.
    trace[2, 1] = True
    trace[4, 7] = True
    resident = torch.tensor([5, 1, 7])
    keep = attention.next_use_keep_indices(trace, resident, 2, after_event=1,
        event_convention='post_query', protected=torch.zeros(3, dtype=torch.bool),
        tie_break='evict_low_index')
    assert keep.tolist() == [1, 2]
    assert resident[keep].tolist() == [1, 7]


def test_next_use_never_used_ties_and_trace_validation(attention):
    trace = torch.zeros(2, 3, dtype=torch.bool)
    options = dict(after_event=1, event_convention='post_query', protected=torch.zeros(3, dtype=torch.bool))
    assert attention.next_use_keep_indices(trace, torch.arange(3), 1,
        tie_break='evict_high_index', **options).tolist() == [0]
    with pytest.raises(ValueError, match='boolean'):
        attention.next_use_keep_indices(trace.float(), torch.arange(3), 1,
            tie_break='evict_high_index', **options)
    with pytest.raises(ValueError, match='post_query'):
        attention.next_use_keep_indices(trace, torch.arange(3), 1,
            tie_break='evict_high_index', **dict(options, event_convention='prefill'))


def nsa_inputs():
    # Independent branch values expose accidental KV sharing or merged softmax.
    return dict(q=torch.zeros(1, 2, 1, dtype=torch.double),
        compressed_k=torch.zeros(1, 1, 2, 1, dtype=torch.double),
        compressed_v=torch.tensor([[[[2.], [6.]]]], dtype=torch.double),
        selection_k=torch.zeros(1, 1, 4, 1, dtype=torch.double),
        selection_v=torch.tensor([[[[10.], [20.], [30.], [40.]]]], dtype=torch.double),
        window_k=torch.zeros(1, 1, 4, 1, dtype=torch.double),
        window_v=torch.tensor([[[[100.], [200.], [300.], [400.]]]], dtype=torch.double),
        gates=torch.tensor([[[.2, .3, .5], [.2, .3, .5]]], dtype=torch.double),
        compression_end_positions=torch.tensor([1, 3]),
        compression_to_selection=torch.eye(2, dtype=torch.double),
        query_position=3, selection_block_size=2, selected_blocks=1, window_size=2,
        forced_blocks=torch.zeros(1, 1, 2, dtype=torch.bool),
        tie_break='evict_high_index', attention_scale=1., selection_scale=1.)


def test_nsa_independent_branches_and_gate_sum(attention):
    inputs = nsa_inputs()
    result, blocks = attention.nsa_reference_step(**inputs)
    # cmp=(2+6)/2, selected=(10+20)/2, window=(300+400)/2.
    torch.testing.assert_close(result, torch.full((1, 2, 1), .2*4 + .3*15 + .5*350, dtype=torch.double))
    assert blocks.tolist() == [[[0]]]


def test_nsa_causal_compression_raw_tokens_and_forced_blocks(attention):
    inputs = nsa_inputs()
    inputs.update(query_position=2, forced_blocks=torch.tensor([[[False, True]]]))
    result, blocks = attention.nsa_reference_step(**inputs)
    # Second compression block is not complete. Selected block 1 includes only token 2.
    torch.testing.assert_close(result, torch.full((1, 2, 1), .2*2 + .3*30 + .5*250, dtype=torch.double))
    assert blocks.tolist() == [[[1]]]
    inputs['compressed_v'][..., 1, :] = 1e8
    inputs['selection_v'][..., 3, :] = 1e8
    inputs['window_v'][..., 3, :] = 1e8
    torch.testing.assert_close(attention.nsa_reference_step(**inputs)[0], result)


def test_nsa_gqa_selection_sums_heads_before_ranking(attention):
    inputs = nsa_inputs()
    inputs.update(q=torch.tensor([[[2.], [-1.]]], dtype=torch.double),
                  compressed_k=torch.tensor([[[[1.], [-1.]]]], dtype=torch.double))
    _, blocks = attention.nsa_reference_step(**inputs)
    # First head favors 0, second favors 1; their sum favors 0 and both share it.
    assert blocks.tolist() == [[[0]]]


def test_nsa_empty_compression_and_backward_are_finite(attention):
    inputs = nsa_inputs()
    inputs.update(query_position=0)
    for name in ('q', 'compressed_k', 'compressed_v', 'selection_k', 'selection_v', 'window_k', 'window_v', 'gates'):
        inputs[name].requires_grad_()
    result, _ = attention.nsa_reference_step(**inputs)
    torch.testing.assert_close(result, torch.full((1, 2, 1), .3*10 + .5*100, dtype=torch.double))
    result.sum().backward()
    for name in ('q', 'compressed_k', 'compressed_v', 'selection_k', 'selection_v', 'window_k', 'window_v', 'gates'):
        assert inputs[name].grad is not None and torch.isfinite(inputs[name].grad).all()


def test_nsa_selected_attention_agrees_with_dense_when_all_blocks_selected(attention):
    inputs = nsa_inputs()
    inputs.update(selected_blocks=2, gates=torch.tensor([[[0., 1., 0.], [0., 1., 0.]]], dtype=torch.double))
    result, _ = attention.nsa_reference_step(**inputs)
    torch.testing.assert_close(result, torch.full((1, 2, 1), 25., dtype=torch.double))


def test_nsa_nonuniform_attention_and_distinct_gqa_groups(attention):
    inputs = nsa_inputs()
    inputs['q'] = torch.tensor([[[2.], [1.], [-2.], [-1.]]], dtype=torch.double)
    for name in ('compressed_k', 'compressed_v', 'selection_k', 'selection_v', 'window_k', 'window_v'):
        inputs[name] = inputs[name].repeat(1, 2, 1, 1)
    inputs['compressed_k'][:] = torch.tensor([[[[1.], [-1.]]]], dtype=torch.double)
    inputs['selection_k'][:] = torch.tensor([[[[1.], [2.], [3.], [4.]]]], dtype=torch.double)
    inputs['gates'] = torch.tensor([[[0., 1., 0.]]], dtype=torch.double).expand(1, 4, 3)
    inputs['forced_blocks'] = torch.zeros(1, 2, 2, dtype=torch.bool)
    output, blocks = attention.nsa_reference_step(**inputs)
    assert blocks.tolist() == [[[0], [1]]]
    expected = [(torch.tensor(keys, dtype=torch.double)*q).softmax(0) @ torch.tensor(values, dtype=torch.double)
                for q, keys, values in [(2, [1, 2], [10, 20]), (1, [1, 2], [10, 20]),
                                        (-2, [3, 4], [30, 40]), (-1, [3, 4], [30, 40])]]
    torch.testing.assert_close(output.flatten(), torch.stack(expected))


def test_nsa_uses_explicit_compression_score_map(attention):
    inputs = nsa_inputs()
    inputs['compression_to_selection'] = torch.tensor([[1., 0.], [1., 2.]], dtype=torch.double)
    _, blocks = attention.nsa_reference_step(**inputs)
    assert blocks.tolist() == [[[1]]]


def test_nsa_gradcheck_away_from_selection_ties(attention):
    inputs = nsa_inputs()
    inputs['q'] = torch.tensor([[[2.], [1.]]], dtype=torch.double)
    inputs['compressed_k'] = torch.tensor([[[[1.], [-1.]]]], dtype=torch.double)
    names = ('q', 'compressed_k', 'compressed_v', 'selection_k', 'selection_v', 'window_k', 'window_v', 'gates')
    tensors = tuple(inputs[name].requires_grad_() for name in names)
    def output(*args):
        return attention.nsa_reference_step(**dict(inputs, **dict(zip(names, args))))[0]
    assert torch.autograd.gradcheck(output, tensors)


@pytest.mark.parametrize('field,value,match', [
    ('forced_blocks', torch.ones(1, 1, 2, dtype=torch.bool), 'protected'),
    ('compression_end_positions', torch.tensor([1., 3.]), 'int64'),
    ('compression_to_selection', -torch.ones(2, 2), 'nonnegative'),
    ('gates', torch.ones(1, 2, 3)*2, 'gates')])
def test_nsa_rejects_invalid_operator_contract(attention, field, value, match):
    inputs = nsa_inputs()
    inputs[field] = value
    with pytest.raises(ValueError, match=match):
        attention.nsa_reference_step(**inputs)
