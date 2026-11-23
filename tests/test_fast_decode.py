"""fast_decode against the native forward on tiny models.

CPU, fp32: the eager reference path (SDPA) and FlexAttention's eager math must reproduce the native logits at
every step, and the SSA's residents must equal the native sweep's on the same tokens. CUDA (skipped without a
GPU): CUDA-graph replay and the bf16 weight copies must be bitwise the eager reference; the compiled + Flex +
graph path must keep the decisions and stay close in logits."""
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm.evaluate import _forward
from needle_task.slm.fast_decode import TILE, FastSSADecoder, FastTransformerDecoder, bf16_linears, fast_greedy_generate
from needle_task.slm.models import LocalLM
from needle_task.ssa import SSAConfig
from needle_task.ssa_parallel import sweep_decisions
from needle_task.transformer import TransformerConfig

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
EAGER = dict(graph=False, compiled=False, flex=False)


def model(arch='ssa', bias=True, kv='float32', window=1, ties=False, norm=False, pos=True, device='cpu', width=16):
    torch.manual_seed(17)
    common = dict(vocab_size=31, max_seq_len=200, n_layers=2, d_model=width, n_heads=2, d_ff=24, dropout=.1)
    if arch == 'ssa':
        cfg = SSAConfig(**common, chunk_size=3, mem_chunks=2, window_chunks=window, seg_bias=bias, kv_dtype=kv,
                        score_norm=norm)
        out = LocalLM(dict(architecture=arch, reader=asdict(cfg), scorer=dict(dim=8, layers=1, age_gain=0., pos_feats=pos)))
        with torch.no_grad():
            out.reader.seg.normal_(0, .15)
            if ties:
                out.scorer.head.weight.zero_()
    else:
        out = LocalLM(dict(architecture=arch, reader=asdict(TransformerConfig(**common))))
    return out.eval().to(device)


def native_residents(m, ids):
    """Residents per chunk step from the native sweep on the whole sequence [B, T, M]."""
    c = m.reader.cfg
    pad = torch.nn.functional.pad(ids, (0, (-ids.shape[1]) % c.chunk_size), value=c.pad_id)
    feats = m.reader.tok(pad).view(ids.shape[0], -1, c.chunk_size, c.d_model)
    return sweep_decisions(m.scorer, feats, feats.shape[1], c).residents


def follow(m, decoder, ids, steps, *, atol=2e-6, rtol=2e-5, random_tokens=False):
    """Prefill, then `steps` tokens, checking logits against the native forward and residents against its sweep."""
    C, orders = m.reader.cfg.chunk_size if m.architecture == 'ssa' else 1, []
    actual = decoder.prefill(ids)
    for _ in range(steps):
        expected = _forward(m, ids, torch.ones_like(ids))[:, -1]
        torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)
        if m.architecture == 'ssa':
            orders.append((ids.shape[1] // C, decoder.order.clone()))
        token = torch.randint(1, 31, (ids.shape[0], 1), device=ids.device) if random_tokens else expected.argmax(-1, keepdim=True)
        ids = torch.cat([ids, token], 1)
        actual = decoder.step(token)
    if orders:
        residents = native_residents(m, ids)
        for chunk, order in orders:                            # the state that reads chunk `chunk`
            assert torch.equal(order, residents[:, chunk]), chunk
    return ids


@pytest.mark.parametrize('bias,kv,window,ties', [(False, 'float32', 1, False), (True, 'float32', 1, False),
                                                 (True, 'bfloat16', 2, False), (False, 'float32', 0, True)])
@pytest.mark.parametrize('length', [1, 2, 3, 4, 23, 24, 25])
@pytest.mark.parametrize('flex', [False, True])
@pytest.mark.parametrize('block', [0, 2, 3])
def test_ssa_matches_native(bias, kv, window, ties, length, flex, block):
    m = model(bias=bias, kv=kv, window=window, ties=ties)
    with torch.no_grad():
        decoder = FastSSADecoder(m, batch=2, flex=flex, block=block)
        follow(m, decoder, torch.randint(1, 31, (2, length)), 14)
    assert decoder.kv.shape[4] == TILE and decoder.slot_ids.shape == (2, 3 + window, 3)   # state never grows


def test_ssa_teacher_forcing_state_and_weights():
    m = model(kv='bfloat16', norm=True)
    modes = [mod.training for mod in m.modules()]
    weights = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        decoder = FastSSADecoder(m, batch=3)
        ids = follow(m, decoder, torch.randint(1, 31, (3, 19)), 40, random_tokens=True)
        order, expected = decoder.order.clone(), decoder.step(ids[:, -1:])
        for block in (0, 2, 5, 64):                            # the same prompt read at once or in blocks lands in the same state
            again = FastSSADecoder(m, batch=3, block=block)
            again.prefill(ids)
            assert torch.equal(again.order, order), block
            torch.testing.assert_close(again.step(ids[:, -1:]), expected, atol=2e-6, rtol=2e-5)
    assert [mod.training for mod in m.modules()] == modes
    assert all(torch.equal(weights[k], v) for k, v in m.state_dict().items())
    assert all(not block.attn.qkv._forward_hooks for block in m.reader.blocks)


@pytest.mark.parametrize('length', [1, 7, 130])
@pytest.mark.parametrize('flex', [False, True])
def test_transformer_matches_native(length, flex):
    m = model('transformer')
    with torch.no_grad():
        decoder = FastTransformerDecoder(m, batch=2, flex=flex)
        ids = follow(m, decoder, torch.randint(1, 31, (2, length)), 6)
        assert torch.equal(fast_greedy_generate(m, ids[:, :length], max_new_tokens=6, device='cpu'), ids)
    assert decoder.kv.shape[4] == 256                          # max_seq_len 200 rounded up to 128-key blocks


def test_fail_closed():
    m = model()
    ids = torch.ones(1, 5, dtype=torch.long)
    with pytest.raises(ValueError, match='no_grad'):
        FastSSADecoder(m).prefill(ids)
    with torch.no_grad():
        decoder = FastSSADecoder(m, max_prompt=24)
        with pytest.raises(ValueError, match='prefill'):
            decoder.step(ids[:, :1])
        with pytest.raises(ValueError, match='rows'):
            decoder.prefill(torch.ones(2, 5, dtype=torch.long))
        with pytest.raises(ValueError, match='tokens'):
            decoder.prefill(torch.ones(1, 3 * decoder.T + 1, dtype=torch.long))
        with pytest.raises(ValueError, match='CUDA'):
            FastSSADecoder(m, graph=True)
        with pytest.raises(ValueError, match='Transformer'):
            FastTransformerDecoder(m)
        with pytest.raises(ValueError, match='window'):
            FastSSADecoder(model(window=2), block=1)
        small = FastTransformerDecoder(model('transformer'), max_len=6)
        small.prefill(ids)
        small.step(ids[:, :1])
        with pytest.raises(ValueError, match='max_len'):
            small.step(ids[:, :1])
    m.reader.cfg = replace(m.reader.cfg, position_mode='reindex')
    with pytest.raises(ValueError, match='original'):
        FastSSADecoder(m)
    with pytest.raises(ValueError, match='eval'):
        FastSSADecoder(model().train())
    m.evaluation_precision = 'bfloat16'
    with pytest.raises(ValueError, match='CUDA'):
        FastSSADecoder(m)


def test_bf16_copies_share_everything_else():
    m = model()
    clone = bf16_linears(m.reader)
    assert clone.tok.weight is m.reader.tok.weight and clone.seg is m.reader.seg
    assert clone.blocks[0].n1.weight is m.reader.blocks[0].n1.weight
    qkv = clone.blocks[0].attn.qkv.weight
    assert qkv.dtype == torch.bfloat16 and torch.equal(qkv, m.reader.blocks[0].attn.qkv.weight.to(torch.bfloat16))
    assert m.reader.blocks[0].attn.qkv.weight.dtype == torch.float32


def run(decoder, ids, tokens):
    """Logits and residents of a teacher-forced pass."""
    logits, orders = [decoder.prefill(ids)], []
    for token in tokens.unbind(1):
        logits.append(decoder.step(token[:, None]))
        if hasattr(decoder, 'order'):
            orders.append(decoder.order.clone())
    return torch.stack(logits), orders


@cuda
@pytest.mark.parametrize('arch', ['ssa', 'transformer'])
@pytest.mark.parametrize('precision', ['float32', 'bfloat16'])
def test_cuda_paths(arch, precision):
    m = model(arch, device='cuda', width=32)                  # compiled Flex needs a head size of at least 16
    m.evaluation_precision = precision
    make = FastSSADecoder if arch == 'ssa' else FastTransformerDecoder
    ids, tokens = torch.randint(1, 31, (2, 25), device='cuda'), torch.randint(1, 31, (2, 40), device='cuda')
    with torch.no_grad():
        reference, orders = run(make(m, batch=2, bf16_copy=False, **EAGER), ids, tokens)
        for switches in (dict(EAGER), dict(EAGER, graph=True)):   # weight copies and graph replay: the same kernels
            logits, same = run(make(m, batch=2, **switches), ids, tokens)
            assert torch.equal(logits, reference), switches
            assert all(torch.equal(a, b) for a, b in zip(same, orders))
        fast, same = run(make(m, batch=2), ids, tokens)           # compiled + Flex + graph
        assert all(torch.equal(a, b) for a, b in zip(same, orders))
        tolerance = dict(atol=1e-4, rtol=1e-4) if precision == 'float32' else dict(atol=.15, rtol=.1)
        torch.testing.assert_close(fast.float(), reference.float(), **tolerance)
        if precision == 'float32':                                # and the reference is the native model
            follow(m, make(m, batch=2, **EAGER), ids, 8, atol=1e-4, rtol=1e-4)


@cuda
@pytest.mark.parametrize('precision', ['float32', 'bfloat16'])
def test_cuda_blocked_prefill(precision):
    m = model(device='cuda', width=32)
    m.evaluation_precision = precision
    ids, tokens = torch.randint(1, 31, (2, 25), device='cuda'), torch.randint(1, 31, (2, 40), device='cuda')
    with torch.no_grad():
        native, orders = run(FastSSADecoder(m, batch=2, bf16_copy=False, **EAGER), ids, tokens)
        reference, same = run(FastSSADecoder(m, batch=2, block=2, bf16_copy=False, **EAGER), ids, tokens)
        assert all(torch.equal(a, b) for a, b in zip(same, orders))
        tolerance = dict(atol=1e-4, rtol=1e-4) if precision == 'float32' else dict(atol=.15, rtol=.1)
        torch.testing.assert_close(reference.float(), native.float(), **tolerance)   # blocks against the one-pass read
        for switches in (dict(EAGER), dict(EAGER, graph=True)):   # the scorer on its own stream: the same kernels
            logits, same = run(FastSSADecoder(m, batch=2, block=2, **switches), ids, tokens)
            assert torch.equal(logits, reference), switches
            assert all(torch.equal(a, b) for a, b in zip(same, orders))
        fast, same = run(FastSSADecoder(m, batch=2, block=2), ids, tokens)
        assert all(torch.equal(a, b) for a, b in zip(same, orders))
        torch.testing.assert_close(fast.float(), reference.float(), **tolerance)
