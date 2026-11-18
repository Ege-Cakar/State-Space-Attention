import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm.models import LocalLM
from needle_task.slm.evaluate import _forward, greedy_generate
from needle_task.slm.cached_decode import CachedDecoder, cached_greedy_generate
from needle_task.ssa import SSAConfig
from needle_task.transformer import TransformerConfig


def model(arch='ssa', bias=False, kv='float32', window=0, ties=False, chunk=3):
    torch.manual_seed(17)
    common = dict(vocab_size=31, max_seq_len=200, n_layers=2, d_model=16,
                  n_heads=2, d_ff=24, dropout=.1)
    if arch == 'ssa':
        cfg = SSAConfig(**common, chunk_size=chunk, mem_chunks=2, window_chunks=window,
                        seg_bias=bias, kv_dtype=kv)
        out = LocalLM(dict(architecture=arch, reader=asdict(cfg),
                           scorer=dict(dim=8, layers=1, age_gain=0., pos_feats=True)))
        with torch.no_grad():
            out.reader.seg.normal_(0, .15)
            if ties:
                out.scorer.head.weight.zero_()
    else:
        cfg = TransformerConfig(**common)
        out = LocalLM(dict(architecture=arch, reader=asdict(cfg)))
    return out.eval()


@pytest.mark.parametrize('bias,kv,window,ties', [
    (False, 'float32', 1, False), (True, 'float32', 1, False),
    (True, 'bfloat16', 2, False), (False, 'float32', 0, True)])
@pytest.mark.parametrize('length', [2, 3, 4, 23, 24, 25])
def test_ssa_logits_and_generation(bias, kv, window, ties, length):
    m = model(bias=bias, kv=kv, window=window, ties=ties)
    ids = torch.randint(1, 31, (2, length))
    with torch.no_grad():
        cache = CachedDecoder(m)
        actual = cache.prefill(ids)
        assert all(t.is_contiguous() for pair in cache.kv for t in pair)
        for step in range(11):
            expected = _forward(m, ids, torch.ones_like(ids))[:, -1]
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            token = expected.argmax(-1, keepdim=True)
            assert torch.equal(actual.argmax(-1, keepdim=True), token)
            ids = torch.cat([ids, token], 1)
            actual = cache.step(token)
            assert all(t.is_contiguous() for pair in cache.kv for t in pair)
        assert cache.positions.shape[1] <= (m.reader.cfg.mem_chunks + window + 1) * 3


@pytest.mark.parametrize('stage', ['prefill', 'step'])
@pytest.mark.parametrize('kind', [0, 1])
def test_noncontiguous_cache_is_rejected(monkeypatch, stage, kind):
    cache = CachedDecoder(model(window=1))
    ids = torch.randint(1, 31, (2, 23))
    def strided(t):
        result = t.transpose(-1, -2).contiguous().transpose(-1, -2)
        assert not result.is_contiguous() and torch.equal(result, t)
        return result
    with torch.no_grad():
        if stage == 'prefill':
            gather, calls = cache._gather, []
            def bad_gather(*args):
                result = gather(*args); calls.append(None)
                return strided(result) if len(calls) == kind + 1 else result
            monkeypatch.setattr(cache, '_gather', bad_gather)
        else:
            cache.prefill(ids)
            pair = list(cache.kv[0]); pair[kind] = strided(pair[kind])
            cache.kv[0] = tuple(pair)
        before = cache.ids
        with pytest.raises(RuntimeError, match=f"Non-contiguous {'KV'[kind]} cache at layer 0"):
            if stage == 'prefill':cache.prefill(ids)
            else:cache.step(torch.ones(2, 1, dtype=torch.long))
        if stage == 'step':assert cache.ids is before


@pytest.mark.parametrize('window', [0])
def test_transformer(window):
    m = model('transformer', window=window)
    ids = torch.randint(1, 31, (2, 9))
    with torch.no_grad():
        cache = CachedDecoder(m)
        actual = cache.prefill(ids)
        for step in range(10):
            expected = _forward(m, ids, torch.ones_like(ids))[:, -1]
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            token = expected.argmax(-1, keepdim=True)
            ids = torch.cat([ids, token], 1)
            actual = cache.step(token)


def test_wrapper_and_modes():
    m = model().train()
    ids = [[3, 7, 9, 11]]
    expected = greedy_generate(m, ids, max_new_tokens=20, context_limit=40, device='cpu')
    actual = cached_greedy_generate(m, ids, max_new_tokens=20, context_limit=40, device='cpu')
    assert torch.equal(actual['sequences'], expected['sequences'])
    assert m.training
    with pytest.raises(ValueError):
        cached_greedy_generate(m, ids, max_new_tokens=20, context_limit=4, device='cpu')
    with pytest.raises(ValueError):
        cached_greedy_generate(m, ids, max_new_tokens=2, context_limit=40, device='cpu',
                               attention_mask=[[1, 1, 1, 0]])


def test_random_teacher_forcing_evictions_and_state():
    m = model(bias=True, kv='bfloat16', window=1)
    m.reader.cfg = replace(m.reader.cfg, score_norm=True)
    ids = torch.randint(1, 31, (3, 19))
    modes = [mod.training for mod in m.modules()]
    weights = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        cache = CachedDecoder(m)
        cache.prefill(ids)
        for _ in range(35):
            token = torch.randint(1, 31, (3, 1))
            ids = torch.cat([ids, token], 1)
            actual = cache.step(token)
            expected = _forward(m, ids, torch.ones_like(ids))[:, -1]
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert [mod.training for mod in m.modules()] == modes
    assert all(torch.equal(weights[k], v) for k, v in m.state_dict().items())
    assert all(not block.attn.qkv._forward_hooks for block in m.reader.blocks)


def test_fail_closed():
    m = model()
    with pytest.raises(ValueError, match='eval'):
        CachedDecoder(m).prefill(torch.ones(1, 3, dtype=torch.long))
    m.reader.cfg = replace(m.reader.cfg, position_mode='reindex')
    with pytest.raises(ValueError, match='original'):
        CachedDecoder(m)
    with pytest.raises(ValueError, match='native'):
        CachedDecoder(torch.nn.Linear(3, 3))
    m = model()
    m.evaluation_precision = 'bfloat16'
    with pytest.raises(ValueError, match='CUDA'):
        cached_greedy_generate(m, [[1, 2]], max_new_tokens=1, context_limit=3, device='cpu')
    assert all(not block.attn.qkv._forward_hooks for block in m.reader.blocks)


def test_cpu_bfloat16_autocast_probe():
    # CPU uses gather attention, while CUDA Flex uses additive slot logits.
    # This smoke probe catches dtype errors; its tolerance is NOT a GPU parity gate.
    m = model(bias=True, kv='bfloat16', window=1)
    ids = torch.randint(1, 31, (2, 23))
    differences = []
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        cache = CachedDecoder(m)
        actual = cache.prefill(ids)
        for _ in range(12):
            expected = _forward(m, ids, torch.ones_like(ids))[:, -1]
            differences.append(float((actual.float() - expected.float()).abs().max()))
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=.005, rtol=.05)
            token = torch.randint(1, 31, (2, 1))
            ids = torch.cat([ids, token], 1)
            actual = cache.step(token)
    print('CPU BF16 autocast maximum absolute logit difference:', max(differences))


def test_backend_validation_and_cpu_guard():
    with pytest.raises(ValueError, match='backend'):
        CachedDecoder(model(), backend='unknown')
    with pytest.raises(ValueError, match='SSA'):
        CachedDecoder(model('transformer'), backend='native_flex')
    m = model().train()
    with pytest.raises(ValueError, match='CUDA'):
        cached_greedy_generate(m, [[1, 2]], max_new_tokens=2, context_limit=4,
                               device='cpu', backend='native_flex')
    assert m.training
    assert all(not block.attn.qkv._forward_hooks for block in m.reader.blocks)


def test_explicit_sdpa_backend():
    m = model()
    kwargs = dict(max_new_tokens=3, context_limit=10, device='cpu')
    default = cached_greedy_generate(m, [[1, 2, 3]], **kwargs)
    explicit = cached_greedy_generate(m, [[1, 2, 3]], backend='sdpa', **kwargs)
    assert torch.equal(default['sequences'], explicit['sequences'])
    assert explicit['attention_backend'] == 'sdpa'


@pytest.mark.parametrize('bias', [False, True])
def test_flex_absolute_scatter_and_ste_arithmetic(monkeypatch, bias):
    # Exercise tensor/slot/query-lane bookkeeping without pretending CPU emulation
    # verifies the CUDA compiler or native kernel's numerical parity.
    from needle_task import ssa_parallel
    import math
    calls = []

    def mask_factory(fn, batch, heads, qlen, klen, **kwargs):
        return fn

    def dense_flex(q, k, v, *, score_mod, block_mask, kernel_options, return_lse=False):
        assert kernel_options is ssa_parallel._FLEX_TILES
        assert q.shape[2] == 64 and k.shape[2] == 54
        b = torch.arange(q.shape[0])[:, None, None, None]
        h = torch.arange(q.shape[1])[None, :, None, None]
        qi = torch.arange(q.shape[2])[None, None, :, None]
        ki = torch.arange(k.shape[2])[None, None, None, :]
        scores = score_mod((q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1]), b, h, qi, ki)
        scores = scores.masked_fill(~block_mask(b, h, qi, ki), float('-inf'))
        out = torch.softmax(scores, -1) @ v
        calls.append(return_lse)
        return (out, torch.logsumexp(scores, -1)) if return_lse else out

    monkeypatch.setattr(ssa_parallel, '_compiled_create_block_mask', mask_factory)
    monkeypatch.setattr(ssa_parallel, '_compiled_flex_attention', dense_flex)
    m = model(bias=bias, window=1)
    cache = CachedDecoder(m, backend='native_flex')
    cache.ids = torch.ones(2, 53, dtype=torch.long)
    cache.order = torch.tensor([[0, 7], [3, 10]])
    memory = (cache.order[:, :, None] * 3 + torch.arange(3)).flatten(1)
    wanted = torch.cat([memory, torch.arange(48, 53).expand(2, -1)], 1)
    q, k, v = torch.randn(2, 2, 1, 8), torch.randn(2, 2, 11, 8), torch.randn(2, 2, 11, 8)
    with torch.no_grad():
        actual = cache._native_flex(q, k, v, wanted, cache._flex_geometry(wanted, memory))
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(8)
        if bias:
            slot_bias = torch.einsum('bhld,mhd->bhlm', q, m.reader.seg.view(2, 2, 8)) / math.sqrt(8)
            logits[..., :6] += slot_bias.repeat_interleave(3, -1)
        expected = torch.softmax(logits, -1) @ v
    torch.testing.assert_close(actual, expected)
    assert calls == [True, True]


@pytest.mark.parametrize('length', [1, 2, 3, 4, 20, 21, 22])
@pytest.mark.parametrize('wrong_drafts', [False, True])
def test_verified_greedy_exact(monkeypatch, length, wrong_drafts):
    from needle_task.slm.cached_decode import verified_cached_greedy_generate
    m = model(bias=True, kv='bfloat16', window=1).train()
    ids = torch.randint(1, 31, (2, length))
    kwargs = dict(max_new_tokens=37, context_limit=100, device='cpu')
    expected = greedy_generate(m, ids, **kwargs)['sequences']
    if wrong_drafts:
        original = CachedDecoder.step
        def wrong_step(self, token):
            return original(self, token).roll(1, -1)
        monkeypatch.setattr(CachedDecoder, 'step', wrong_step)
    result = verified_cached_greedy_generate(m, ids, **kwargs)
    assert torch.equal(result['sequences'], expected)
    assert result['strategy'] == 'native_verified_cached_decode'
    assert result['native_verification_calls'] > 0
    if wrong_drafts:
        assert result['draft_mismatches'] > 0
    assert m.training


def test_all_prefill_logits_and_verified_guards():
    from needle_task.slm.cached_decode import verified_cached_greedy_generate
    m = model()
    ids = torch.randint(1, 31, (2, 11))
    with torch.no_grad():
        actual = CachedDecoder(m).prefill(ids, return_all_logits=True)
        expected = _forward(m, ids, torch.ones_like(ids))
        assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match='SSA'):
        verified_cached_greedy_generate(model('transformer'), ids,
            max_new_tokens=3, context_limit=20, device='cpu')
    with pytest.raises(ValueError, match='context_limit'):
        verified_cached_greedy_generate(m, ids, max_new_tokens=10,
            context_limit=20, device='cpu')


@pytest.mark.parametrize('length', [31, 32, 33])
def test_verified_bfloat16_128_tokens(length):
    from needle_task.slm.cached_decode import verified_cached_greedy_generate
    m = model(bias=True, kv='bfloat16', window=1, chunk=16)
    ids = torch.randint(1, 31, (1, length))
    kwargs = dict(max_new_tokens=128, context_limit=200, device='cpu')
    with torch.autocast('cpu', dtype=torch.bfloat16):
        expected = greedy_generate(m, ids, **kwargs)['sequences']
        actual = verified_cached_greedy_generate(m, ids, **kwargs)
    assert torch.equal(actual['sequences'], expected)
    assert actual['drafted_tokens_per_row'] >= 128
    assert actual['native_verification_calls'] <= 128
