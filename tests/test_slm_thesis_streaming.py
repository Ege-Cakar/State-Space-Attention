"""Tiny CPU correctness checks; no throughput or research-quality claims."""
import pytest
import torch
import torch.nn.functional as F

from needle_task.transformer import TransformerConfig, TransformerLM, rotate_half
from needle_task.slm.thesis_streaming import StreamingTransformer


def model(**kwargs):
    torch.manual_seed(41)
    return TransformerLM(TransformerConfig(vocab_size=19, max_seq_len=64, n_layers=2,
        d_model=16, n_heads=2, d_ff=24, dropout=0, **kwargs)).eval()


def adapter(m, policy='full', *, capacity=None, window=None, sinks=None,
            convention='streaming', tie='evict_low_index'):
    return StreamingTransformer(m, policy=policy, capacity=capacity, window=window,
        sinks=sinks, tie_break=tie, prefill_convention=convention)


def tokens(length=13):
    return torch.arange(2 * length).reshape(2, length) % 19


@torch.no_grad()
def dense_window(m, ids, window, sinks):
    x = m.tok_emb(ids)
    length = ids.shape[1]
    p = torch.arange(length)
    mask = (p[None, :] <= p[:, None]) & ((p[None, :] < sinks) |
           (p[None, :] >= p[:, None] - window + 1))
    for block in m.blocks:
        attn = block.attn
        q, k, v = attn.qkv(block.attn_norm(x)).view(2, length, 3, 2, 8).unbind(2)
        q, k, v = [z.transpose(1, 2) for z in (q, k, v)]
        cos, sin = attn.rope(length, x.device, q.dtype)
        q, k = [z * cos + rotate_half(z) * sin for z in (q, k)]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
            scale=attn.attention_multiplier / 8 ** .5)
        x = x + attn.out(y.transpose(1, 2).reshape(2, length, 16))
        x = x + block.ffn(block.ffn_norm(x))
    return F.linear(m.norm(x), m.tok_emb.weight)


@pytest.mark.parametrize('convention', ['streaming', 'full_prefill_then_trim'])
def test_full_matches_existing_forward(convention):
    m, ids = model(attention_multiplier=1.7), tokens()
    stream = adapter(m, convention=convention)
    cache = stream.new_cache()
    actual = stream.prefill(ids[:, :-1], cache, return_all_logits=True)
    last = stream.step(ids[:, -1], cache)
    torch.testing.assert_close(torch.cat((actual, last[:, None]), 1), m(ids), atol=2e-7, rtol=2e-6)
    assert not actual.requires_grad and not last.requires_grad


@pytest.mark.parametrize('window,sinks', [(1, 0), (3, 2), (2, 7)])
def test_sinks_window_matches_independent_dense_reference(window, sinks):
    m, ids = model(), tokens()
    stream = adapter(m, 'swa_sinks', window=window, sinks=sinks)
    cache = stream.new_cache()
    actual = stream.prefill(ids, cache, return_all_logits=True)
    torch.testing.assert_close(actual, dense_window(m, ids, window, sinks), atol=2e-7, rtol=2e-6)
    expected = [p for p in range(ids.shape[1]) if p < sinks or p >= ids.shape[1] - window]
    for layer in cache.layers:
        assert layer.positions.tolist() == [expected, expected]


@pytest.mark.parametrize('convention', ['streaming', 'full_prefill_then_trim'])
def test_full_capacity_tova_is_full_attention(convention):
    m, ids = model(), tokens()
    stream = adapter(m, 'tova', capacity=20, convention=convention)
    cache = stream.new_cache()
    actual = stream.prefill(ids, cache, return_all_logits=True)
    torch.testing.assert_close(actual, m(ids), atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize('policy', ['swa_sinks', 'tova'])
def test_long_stream_has_bounded_real_storage(policy):
    stream = adapter(model(), policy, **({'window': 3, 'sinks': 2} if policy == 'swa_sinks' else {'capacity': 5}))
    cache = stream.new_cache()
    for i in range(100):
        stream.step(torch.tensor([i % 19, (i + 3) % 19]), cache)
        for layer in cache.layers:
            assert layer.key.shape[2] <= 5
            for tensor in (layer.key, layer.value, layer.positions):
                assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    report = stream.cache_bytes(cache)
    expected = sum(t.numel() * t.element_size() for layer in cache.layers
                   for t in (layer.key, layer.value, layer.positions))
    assert report == {'payload_bytes': expected, 'storage_bytes': expected}
    assert cache.next_position == 100


def test_full_prefill_trim_uses_last_query_and_independent_batch_gathers():
    m, ids = model(), tokens()
    # Equal zero queries force ties, independently of key/value contents.
    for block in m.blocks:
        block.attn.qkv.weight.data[:16].zero_()
    for tie, expected in [('evict_low_index', [10, 11, 12]), ('evict_high_index', [0, 1, 2])]:
        stream = adapter(m, 'tova', capacity=3, convention='full_prefill_then_trim', tie=tie)
        cache = stream.new_cache()
        actual = stream.prefill(ids, cache, return_all_logits=True)
        torch.testing.assert_close(actual, m(ids), atol=2e-7, rtol=2e-6)
        for layer in cache.layers:
            assert layer.positions.tolist() == [expected, expected]
            assert layer.key.untyped_storage().nbytes() == layer.key.numel() * layer.key.element_size()


def test_tova_step_gathers_from_current_headmean_oracle(monkeypatch):
    import needle_task.slm.thesis_streaming as module
    original = module.tova_keep_indices
    seen = []
    def checked(attention, capacity, *, protected, tie_break):
        assert not protected.any()
        scores = attention.mean(1)
        oracle = torch.stack([torch.tensor(sorted(sorted(range(scores.shape[1]),
            key=lambda j: (-float(row[j]), -j))[:capacity])) for row in scores])
        actual = original(attention, capacity, protected=protected, tie_break=tie_break)
        assert torch.equal(actual.cpu(), oracle)
        seen.append(actual)
        return actual
    monkeypatch.setattr(module, 'tova_keep_indices', checked)
    stream = adapter(model(), 'tova', capacity=2)
    retain = stream._retain
    def checked_retain(k, v, positions, attention, current):
        scores = attention.mean(1)
        indices = [sorted(sorted(range(scores.shape[1]), key=lambda j: (-float(row[j]), -j))[:2])
                   for row in scores]
        result = retain(k, v, positions, attention, current)
        for b, selected in enumerate(indices):
            index = torch.tensor(selected, device=k.device)
            torch.testing.assert_close(result.key[b], k[b].index_select(1, index))
            torch.testing.assert_close(result.value[b], v[b].index_select(1, index))
            assert torch.equal(result.positions[b], positions[b, index])
        return result
    monkeypatch.setattr(stream, '_retain', checked_retain)
    cache = stream.new_cache()
    stream.prefill(tokens(), cache)
    assert seen and any(not torch.equal(x[0], x[1]) for x in seen)


def test_cache_reset_batch_mismatch_and_owner():
    stream = adapter(model())
    cache = stream.new_cache()
    stream.step(torch.tensor([1, 2]), cache)
    with pytest.raises(ValueError, match='batch'):
        stream.step(torch.tensor([1]), cache)
    with pytest.raises(ValueError, match='empty'):
        stream.prefill(tokens(), cache)
    with pytest.raises(ValueError, match='owner'):
        adapter(stream.model).step(torch.tensor([1, 2]), cache)
    cache.reset()
    stream.step(torch.tensor([1]), cache)
    assert cache.next_position == 1 and cache.batch_size == 1


def test_rejects_unsupported_modes_and_training():
    with pytest.raises(ValueError, match='standard'):
        adapter(model(attention_mode='norm_softmax'))
    with pytest.raises(ValueError, match='conv'):
        adapter(model(input_conv_width=3))
    m = model()
    stream = adapter(m)
    m.train()
    with pytest.raises(ValueError, match='eval'):
        stream.step(torch.tensor([1]), stream.new_cache())
    with pytest.raises(ValueError, match='convention'):
        adapter(model(), convention='unknown')


def test_no_future_leakage():
    m, ids = model(), tokens()
    for policy, kwargs in [('full', {}), ('swa_sinks', {'window': 2, 'sinks': 1}), ('tova', {'capacity': 3})]:
        stream = adapter(m, policy, **kwargs)
        altered = ids.clone()
        altered[:, 6:] = (altered[:, 6:] + 1) % 19
        first = stream.prefill(ids, stream.new_cache(), return_all_logits=True)
        second = stream.prefill(altered, stream.new_cache(), return_all_logits=True)
        torch.testing.assert_close(first[:, :6], second[:, :6], atol=0, rtol=0)


def test_absolute_rope_after_eviction_beyond_configured_context():
    m = model()
    stream = adapter(m, 'swa_sinks', window=1, sinks=0)
    cache = stream.new_cache()
    final_position = m.cfg.max_seq_len + 7
    for _ in range(final_position + 1):
        stream.step(torch.tensor([3]), cache)
    attn = m.blocks[0].attn
    x = m.blocks[0].attn_norm(m.tok_emb(torch.tensor([[3]])))
    _, key, _ = attn.qkv(x).view(1, 1, 3, 2, 8).unbind(2)
    key = key.transpose(1, 2)
    cos, sin = attn.rope(final_position + 1, key.device, key.dtype)
    expected = key * cos[:, :, -1:] + rotate_half(key) * sin[:, :, -1:]
    torch.testing.assert_close(cache.layers[0].key, expected)
    assert cache.layers[0].positions.tolist() == [[final_position]]


def test_zero_capacity_tova_retains_no_tensor_payload():
    stream = adapter(model(), 'tova', capacity=0)
    cache = stream.new_cache()
    logits = stream.prefill(tokens(5), cache)
    assert torch.isfinite(logits).all()
    assert stream.cache_bytes(cache) == {'payload_bytes': 0, 'storage_bytes': 0}
    assert all(layer.key.shape[2] == 0 for layer in cache.layers)


@pytest.mark.parametrize('policy,kwargs,convention', [
    ('full', {}, 'streaming'), ('full', {}, 'full_prefill_then_trim'),
    ('swa_sinks', {'window': 3, 'sinks': 1}, 'streaming'),
    ('tova', {'capacity': 3}, 'streaming'),
    ('tova', {'capacity': 3}, 'full_prefill_then_trim'),
])
def test_final_only_prefill_matches_diagnostic_and_next_step(policy, kwargs, convention):
    stream = adapter(model(), policy, convention=convention, **kwargs)
    ids = tokens()
    final_cache, all_cache = stream.new_cache(), stream.new_cache()
    final = stream.prefill(ids, final_cache)
    diagnostic = stream.prefill(ids, all_cache, return_all_logits=True)
    assert final.shape == (2, 19) and diagnostic.shape == (2, ids.shape[1], 19)
    torch.testing.assert_close(final, diagnostic[:, -1], atol=2e-7, rtol=2e-6)
    for a, b in zip(final_cache.layers, all_cache.layers):
        torch.testing.assert_close(a.key, b.key, atol=0, rtol=0)
        torch.testing.assert_close(a.value, b.value, atol=0, rtol=0)
        assert torch.equal(a.positions, b.positions)
    next_ids = torch.tensor([5, 7])
    torch.testing.assert_close(stream.step(next_ids, final_cache),
                               stream.step(next_ids, all_cache), atol=0, rtol=0)
