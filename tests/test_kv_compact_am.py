"""Attention Matching: the condensed algorithms equal the authors' classes (github.com/
adamzweiger/compaction at 2020f6d, run when present at AM_OFFICIAL, default .scratch/am-official) on the same
inputs and RNG state; with t = T they reproduce full attention; the decoder matches an explicit reference and,
when the context fits the budget, the native model; question boundaries and budgets follow kv_compact_am."""
import ast
import functools
import math
import os
import random
import sys
import textwrap
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm.kv_compact_am import (AM, COMPACT, CompactedDecoder, am_greedy_generate, compacted_size,
                                           context_length, highest_attention, omp)
from needle_task.slm.kv_evict import eviction_settings, evicting_forward
from needle_task.slm.kv_evict_paper import _finish, _project, _scale
from needle_task.slm.models import LocalLM
from test_slm_models import tiny

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = Path(os.environ.get('AM_OFFICIAL', ROOT/'.scratch/am-official'))/'compaction/algorithms'
official = pytest.mark.skipif(not (OFFICIAL/'omp.py').exists(), reason='authors\' code not present')


def _classes():
    """CompactionAlgorithm, HighestAttentionKeysCompaction and OMPCompaction from their sources (no package imports)."""
    ns = dict(torch=torch, F=F, Tuple=Tuple, Dict=Dict, List=List, Optional=Optional, ABC=ABC, abstractmethod=abstractmethod)
    for file, name in (('base.py', 'CompactionAlgorithm'), ('highest_attention_keys.py', 'HighestAttentionKeysCompaction'),
                       ('omp.py', 'OMPCompaction')):
        src = (OFFICIAL/file).read_text()
        node = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == name)
        exec(textwrap.dedent(ast.get_source_segment(src, node)), ns)
    return ns


def kvq(T=160, n=None, d=64, seed=0, dtype=torch.float32, duplicates=0):
    g = torch.Generator().manual_seed(seed)
    K, V = torch.randn(T, d, generator=g) * 2, torch.randn(T, d, generator=g)
    Q = torch.randn(n or T, d, generator=g) * 2
    if duplicates: K[-duplicates:] = K[:duplicates]           # rank-deficient mass features: drops and fallbacks
    return K.to(dtype), V.to(dtype), Q.to(dtype)


def same(ours, theirs):
    C1, beta, C2, idx = ours
    assert idx.tolist() == list(theirs[3])
    for a, b in zip((C1, beta, C2), theirs[:3]): assert a.dtype == b.dtype and torch.equal(a, b)


@official
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('t', [8, 40])
def test_highest_attention_equals_their_class(t, dtype):
    ns = _classes(); K, V, Q = kvq(dtype=dtype)
    cls = ns['HighestAttentionKeysCompaction'](nnls_iters=2, nnls_lower_bound=math.exp(-3), nnls_upper_bound=math.exp(3),
                                               score_method='rms', c2_method='lsq')
    torch.manual_seed(5); theirs = cls.compute_compacted_cache(K, V, Q, t)
    torch.manual_seed(5); same(highest_attention(K, V, Q, t, 64 ** -0.5), theirs)


@official
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('t,k,interval,duplicates', [(8, 1, 1, 0), (40, 1, 1, 0), (40, 4, 2, 0), (30, 1, 1, 40), (30, 4, 2, 40)])
def test_omp_equals_their_class(t, k, interval, duplicates, dtype):
    ns = _classes(); K, V, Q = kvq(dtype=dtype, duplicates=duplicates)
    cls = ns['OMPCompaction'](nnls_iters=0, nnls_upper_bound=math.exp(7), drop_key_beta_cutoff=-7, c2_method='lsq',
                              k_choice=k, nnls_interval=interval)
    ours = COMPACT['omp_fast'] if (k, interval) == (4, 2) else functools.partial(omp, k=k, interval=interval)
    same(ours(K, V, Q, t, 64 ** -0.5), cls.compute_compacted_cache(K, V, Q, t))


@pytest.mark.parametrize('method', ['highest_attention', 'omp'])
def test_full_budget_reproduces_attention_with_appended_keys(method):
    """t = T: same output and mass for new queries, so attention over [compacted; appended keys] is unchanged."""
    K, V, Q = kvq(T=48, n=200, d=16, seed=1); s = 0.25
    torch.manual_seed(0); C1, beta, C2, idx = COMPACT[method](K, V, Q, 48, s)
    assert sorted(idx.tolist()) == list(range(48))
    q, Kx, Vx = kvq(T=6, n=30, d=16, seed=2)[2], *kvq(T=6, d=16, seed=3)[:2]
    full = torch.softmax(q @ torch.cat([K, Kx]).T * s, -1) @ torch.cat([V, Vx])
    logits = torch.cat([q @ C1.T * s + beta, q @ Kx.T * s], -1)
    torch.testing.assert_close(torch.softmax(logits, -1) @ torch.cat([C2, Vx]), full, atol=1e-4, rtol=1e-4)


def model(seed=3):
    torch.manual_seed(seed); return LocalLM(tiny('transformer')).eval()


def ids(n, seed=0):
    return torch.randint(1, 32, (1, n), generator=torch.Generator().manual_seed(seed))


def reference(m, context, rest, t, method):
    """Explicit: dense context read, per-head compaction with the module's algorithms, then each later token
    attends token by token to softmax(beta + q C_k^T s, q k_new^T s) over [C_v; v_new]."""
    r, T, L = m.reader, context.size(1), rest.size(1); x = r.tok_emb(context); pos = torch.arange(T); cache = []
    torch.manual_seed(0)
    for block in r.blocks:
        q, k, v = _project(block, x, pos); s = _scale(block.attn)
        cache.append([COMPACT[method](k[0, h], v[0, h], q[0, h], t, s)[:3] if T > t else (k[0, h], torch.zeros(T), v[0, h])
                      for h in range(k.size(1))])
        x = _finish(block, x, F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=s))
    x = r.tok_emb(rest); pos = torch.arange(T, T + L)
    for block, heads in zip(r.blocks, cache):
        q, k, v = _project(block, x, pos); s = _scale(block.attn); y = torch.zeros_like(q)
        for h, (C1, beta, C2) in enumerate(heads):
            for i in range(L):
                w = torch.softmax(torch.cat([q[0, h, i] @ C1.T * s + beta, q[0, h, i] @ k[0, h, :i + 1].T * s]), -1)
                y[0, h, i] = w @ torch.cat([C2, v[0, h, :i + 1]])
        x = _finish(block, x, y)
    return F.linear(r.norm(x), r.tok_emb.weight)


@pytest.mark.parametrize('method', ['highest_attention', 'omp'])
@pytest.mark.parametrize('t', [9, 24, 40])
def test_decoder_matches_reference_in_any_split(method, t):
    m, x = model(), ids(40)
    with torch.no_grad():
        ref = reference(m, x[:, :32], x[:, 32:], t, method)
        torch.manual_seed(0); d = CompactedDecoder(m, method); d.compact(x[:, :32], t)
        out = torch.cat([d.feed(x[:, 32:35]), d.feed(x[:, 35:36]), d.feed(x[:, 36:])], 1)
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
        assert {k.size(2) for k in d.k} == {min(t, 32) + 8} and d.length == 40
        if t >= 32: torch.testing.assert_close(out, m(x)[:, 32:], atol=1e-5, rtol=1e-5)   # nothing compacted


@pytest.mark.parametrize('policy', sorted(AM))
def test_generation_budget_and_native_equivalence_under_budget(policy):
    m, x = model(), ids(30)
    assert compacted_size(policy, 4, 8) == (576 - 4 - (7 if policy.endswith('reserve') else 0))
    with torch.no_grad():
        seq = am_greedy_generate(m, x, max_new_tokens=6, context_limit=64, device='cpu', policy=policy, context_length=26)
        native = x
        for _ in range(6): native = torch.cat([native, m(native)[:, -1:].argmax(-1)], 1)
    assert torch.equal(seq['sequences'], native)         # 26 context tokens fit in t: nothing compacted
    with pytest.raises(ValueError):
        am_greedy_generate(m, x, max_new_tokens=6, context_limit=64, device='cpu', policy=policy, context_length=30)


def test_compaction_happens_and_stays_bounded(monkeypatch):
    """With the budget scaled down, the cache at the answer is exactly the budget (append) or never exceeds it (reserve)."""
    import needle_task.slm.kv_compact_am as am
    m, x = model(), ids(40)
    for policy, peak in (('am_highest_attention_append', 16 + 5), ('am_omp_reserve', 16)):
        monkeypatch.setitem(am.AM[policy], 'budget', 16); sizes = []
        real = am.CompactedDecoder.feed
        monkeypatch.setattr(am.CompactedDecoder, 'feed', lambda self, i: (sizes.append(self.k[0].size(2) + i.size(1)), real(self, i))[1])
        with torch.no_grad():
            am_greedy_generate(m, x, max_new_tokens=6, context_limit=64, device='cpu', policy=policy, context_length=36)
        assert sizes[0] == 16 - (5 if policy.endswith('reserve') else 0) and max(sizes) == peak
        monkeypatch.setattr(am.CompactedDecoder, 'feed', real)


class CharTokenizer:
    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        return dict(input_ids=[ord(c) for c in text], offset_mapping=[(i, i + 1) for i in range(len(text))])


RULER = {  # RULER templates (question sections as in kvpress's simonjegou/ruler split)
    'niah_multiquery': ('Some special magic numbers are hidden within the following text. Make sure to memorize it. '
                        'I will quiz you about the numbers afterwards.\n{c}\n', 'What are all the special magic numbers for a, b mentioned in the provided text?',
                        ' The special magic numbers for a, b mentioned in the provided text are'),
    'niah_single_1': ('A special magic number is hidden within the following text.\n{c}\n',
                      'What is the special magic number for x mentioned in the provided text?', ' The special magic number for x is'),
    'vt': ('Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n{c}\n',
           'Question: Find all variables that are assigned the value 1 in the text above.', ' Answer: According to the chain(s)'),
    'cwe': ('Below is a numbered list of words.\n{c}\n', 'Question: What are the 10 most common words in the above list?', ' Answer: The top 10'),
    'fwe': ('Read the following coded text and track the frequency of each coded word. {c}\n',
            "Question: Do not provide any explanation. Please ignore the dots '....'. What are the three most frequently appeared words?", ' Answer:'),
    'qa_2': ('Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\n'
             'The following are given documents.\n\n{c}\n\n', 'Answer the question based on the given documents. Only give me the answer and do not '
             'output any other words.\n\nQuestion: Who? ', ' Answer:'),
}


@pytest.mark.parametrize('task', sorted(RULER))
def test_ruler_question_starts_at_kvpress_split(task):
    head, question, prefix = RULER[task]; context = head.format(c='Question: decoy. ' * 3 + 'The grass is green. ' * 20)
    row = dict(task=task, input=context + question, training_prompt=context + question + prefix)
    n = context_length(row, [ord(c) for c in row['training_prompt']], CharTokenizer())
    assert row['training_prompt'][n:] == question + prefix
    with pytest.raises(ValueError):
        context_length(row, [ord(c) for c in row['training_prompt']][:-1], CharTokenizer())
    assert context_length(dict(task='mkvt', query_token_start=7476), list(range(7480))) == 7476


def test_settings_and_refusals():
    assert eviction_settings('am_omp_reserve') == dict(policy='am_omp_reserve', **AM['am_omp_reserve'])
    assert AM['am_highest_attention_append']['w_bounds'] == [math.exp(-3), math.exp(3)]   # JSON round-trips
    assert COMPACT['omp_fast'].keywords == dict(k=4, interval=2)
    assert (AM['am_omp_fast_reserve']['keys_per_step'], AM['am_omp_fast_reserve']['nnls_interval']) == (4, 2)
    with pytest.raises(ValueError, match='MQAR'):
        evicting_forward(model(), ids(8), 'am_omp_append', context_limit=64)


def test_evaluator_runs_am_on_mkvt_rows_and_records_settings(tmp_path):
    import json
    from needle_task.slm import evaluate
    from needle_task.slm.prepare import prepare_supervised_jsonl
    g = torch.Generator().manual_seed(0); rows = []
    for i in range(3):
        x = torch.randint(1, 32, (40,), generator=g).tolist()
        rows.append(dict(id=f'mkvt{i}', task='mkvt', input_ids=x, labels=[-100] * 37 + x[37:], query_token_start=33))
    (tmp_path/'mkvt.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    prepare_supervised_jsonl(tmp_path/'mkvt.jsonl', tmp_path/'mkvt', format='tokens', tokenizer_name='symbols',
                             tokenizer_revision='v1', split='test', vocab_size=32)
    for policy in sorted(AM):
        result = evaluate.evaluate_prepared(model(), tmp_path/'mkvt', metric='mkvt_answer_exact', max_new_tokens=3,
                                            context_limit=64, device='cpu', generation_length='reference_length',
                                            kv_eviction=policy, include_predictions=True)
        assert result['kv_eviction'] == json.loads(json.dumps(eviction_settings(policy)))
        native = evaluate.evaluate_prepared(model(), tmp_path/'mkvt', metric='mkvt_answer_exact', max_new_tokens=3,
                                            context_limit=64, device='cpu', generation_length='reference_length',
                                            include_predictions=True)
        assert [p['prediction'] for p in result['predictions']] == [p['prediction'] for p in native['predictions']]
