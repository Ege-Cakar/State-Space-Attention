"""Evaluation-only RoPE distance cap: exact when the cap cannot bind, matches an
independent per-token reference when it does, and the per-position NLL reproduces heldout_nll."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm.data import TokenCorpus, write_corpus
from needle_task.slm.evaluate import heldout_nll
from needle_task.slm.models import LocalLM
from needle_task.slm.position_cap import capped_positions, position_nll, ssa_memory_distance_cap, transformer_logits
from needle_task.transformer import rotate_half
from test_slm_models import tiny


def transformer(seed=3):
    torch.manual_seed(seed); return LocalLM(tiny('transformer')).eval()


def ssa(seed=3):
    torch.manual_seed(seed); return LocalLM(tiny('ssa')).eval()


def test_capped_positions_bound_every_distance_and_keep_recent_keys():
    keys = torch.arange(24)
    for start in range(0, 24, 4):
        p = capped_positions(start, keys[:start+4], 8, 4)
        for i in range(start, start+4):
            d = i - p[:i+1]
            assert d.max() <= 8+3 and (d >= 0).all()
        recent = keys[:start+4] >= start - 8
        assert torch.equal(p[recent], keys[:start+4][recent])


def reference(m, ids, cap, chunk=4):
    """Per-query-token attention with explicitly capped key positions (no chunked SDPA)."""
    r = m.reader; T = ids.size(1); x = r.tok_emb(ids)
    for block in r.blocks:
        a = block.attn
        q, k, v = a.qkv(block.attn_norm(x)).view(T, 3, a.n_heads, a.head_dim).unbind(1)
        def rope(t, p):
            f = torch.outer(torch.as_tensor(p).float().reshape(-1), a.rope.inv_freq); e = torch.cat((f, f), -1)
            return t * e.cos() + rotate_half(t) * e.sin()
        out = []
        for i in range(T):
            pos = [max(j - j % chunk, i - i % chunk - cap) + j % chunk for j in range(i+1)]
            qi = rope(q[i:i+1].transpose(0, 1), [i])                      # [H,1,Dh]
            kj = torch.stack([rope(k[j:j+1].transpose(0, 1), [pos[j]]) for j in range(i+1)], 2)[:, 0]
            w = (qi @ kj.transpose(1, 2) * a.attention_multiplier / math.sqrt(a.head_dim)).softmax(-1)
            out.append((w @ v[:i+1].transpose(0, 1)).transpose(0, 1).reshape(1, -1))
        x = x + a.out(torch.cat(out)[None]); x = x + block.ffn(block.ffn_norm(x))
    return torch.nn.functional.linear(r.norm(x), r.tok_emb.weight)


def test_transformer_cap_is_native_when_unbound_and_matches_reference_when_bound():
    m, ids = transformer(), torch.randint(1, 32, (1, 30), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(transformer_logits(m, ids, 64, chunk=4), m(ids), atol=1e-5, rtol=1e-5)
        capped = transformer_logits(m, ids, 8, chunk=4)
        torch.testing.assert_close(capped, reference(m, ids, 8), atol=1e-5, rtol=1e-5)
        assert torch.equal(capped[:, :12], transformer_logits(m, ids, 64, chunk=4)[:, :12])
        assert not torch.allclose(capped[:, 12:], m(ids)[:, 12:], atol=1e-4)


def test_ssa_cap_is_exact_when_unbound_changes_only_far_reads_and_is_evaluation_only():
    m, ids = ssa(), torch.randint(1, 32, (1, 40), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        native = m(ids)
        with ssa_memory_distance_cap(64): unbound = m(ids)
        with ssa_memory_distance_cap(4): capped = m(ids)
    assert torch.equal(unbound, native)                     # CPU default is the same gather path
    assert torch.equal(capped[:, :6], native[:, :6]) and not torch.equal(capped, native)
    with pytest.raises(ValueError), torch.no_grad(), ssa_memory_distance_cap(3): m(ids)
    m.train()
    with pytest.raises(ValueError), ssa_memory_distance_cap(4): m(ids)


@pytest.mark.parametrize('make', [transformer, ssa])
def test_position_nll_reproduces_heldout_nll(tmp_path, make):
    rng = np.random.default_rng(0)
    write_corpus(tmp_path/'c', [rng.integers(3, 32, n).tolist() for n in (17, 40, 9)], vocab_size=32, provenance={})
    corpus, m = TokenCorpus(tmp_path/'c'), make()
    nll, targets = position_nll(m, corpus, context=16, device='cpu')
    ref = heldout_nll(m, corpus, batch_rows=1, context=16, device='cpu')
    assert math.isclose(float(nll.sum()), ref['nll'], rel_tol=1e-6) and int(targets.sum()) == ref['targets']
    assert targets[0] == 0 and int(targets[1]) == math.ceil(66/16)
