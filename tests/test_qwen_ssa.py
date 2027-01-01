"""Qwen3 as a frozen SSA reader (the Qwen3 scorer retrofit), on a tiny randomly initialised Qwen3 with grouped-query
attention: a memory that never fills reproduces the Hugging Face logits, a sliding-window memory reproduces a
Hugging Face forward under the matching attention mask, and only the scorer trains."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
transformers = pytest.importorskip('transformers')
from needle_task import ssa_parallel as sp
from needle_task.slm.qwen_ssa import QwenSSALM, QwenSSAReader

C, T, V = 4, 9, 50


def tiny_qwen(seed=0, **changes):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = dict(vocab_size=V, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
               num_key_value_heads=2, head_dim=8, max_position_embeddings=128, rope_theta=1000.0, tie_word_embeddings=True,
               attention_dropout=0.0, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    hf = Qwen3ForCausalLM(Qwen3Config(**{**cfg, **changes})).eval()
    for p in hf.parameters(): torch.nn.init.normal_(p, 0., 0.3)        # norm weights away from 1, sharp attention
    return hf


def read(reader, ids, mem):
    return sp.forward_parallel(reader, ids, mem, embeddings=sp.frozen_features(reader, ids, 'tokens').flatten(1, 2))


@pytest.mark.parametrize('length', [T * C, T * C - 3])
def test_unfilled_memory_reproduces_hugging_face_logits(length):
    hf = tiny_qwen(); ids = torch.randint(0, V, (2, length))
    reader = QwenSSAReader(hf, mem_chunks=T, window_chunks=1, chunk_size=C)
    with torch.no_grad():
        ours = read(reader, ids, sp.replay(2, T, reader.cfg, 'cpu', sp.decide_recency(C)))
        assert torch.allclose(ours, hf(ids).logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('M,w', [(2, 1), (1, 3)])
def test_sliding_window_memory_matches_the_masked_hugging_face_forward(M, w):
    """Drop-oldest memory = the M + w chunks before the query chunk; the same set as an additive 4-D mask."""
    hf = tiny_qwen(1); ids = torch.randint(0, V, (1, T * C))
    reader = QwenSSAReader(hf, mem_chunks=M, window_chunks=w, chunk_size=C)
    q, k = torch.arange(T * C)[:, None], torch.arange(T * C)[None]
    allowed = (k <= q) & (k // C >= q // C - (M + w))
    mask = torch.zeros(T * C, T * C).masked_fill(~allowed, torch.finfo(torch.float32).min)[None, None]
    with torch.no_grad():
        ours = read(reader, ids, sp.replay(1, T, reader.cfg, 'cpu', sp.decide_recency(C)))
        theirs = hf(ids, attention_mask=mask).logits
        assert torch.allclose(ours, theirs, atol=1e-4, rtol=1e-4)
        assert not torch.allclose(theirs, hf(ids).logits, atol=1e-2)       # the mask binds


def test_only_the_scorer_trains_and_token_step_runs():
    hf = tiny_qwen(2); ids = torch.randint(0, V, (2, T * C))
    model = QwenSSALM(hf, mem_chunks=2, window_chunks=1, chunk_size=C, scorer=dict(dim=8, layers=1, age_gain=0., pos_feats=False))
    assert {n.split('.')[0] for n, p in model.named_parameters() if p.requires_grad} == {'scorer'}
    model.train()
    assert not model.reader.training and model.scorer.training
    logits, mem, *_, scores = model(ids, attention_mask=torch.ones_like(ids, dtype=torch.bool), return_aux=True)
    assert logits.shape == (2, T * C, V) and scores.shape == (mem.E, 2, 3)
    scores.sum().backward()
    assert all(p.grad is not None for p in model.scorer.inp.parameters()) and hf.model.embed_tokens.weight.grad is None


def test_unsupported_shapes_are_refused():
    with pytest.raises(ValueError):
        QwenSSAReader(tiny_qwen(head_dim=16), mem_chunks=2, window_chunks=1, chunk_size=C)   # heads * head_dim != hidden
