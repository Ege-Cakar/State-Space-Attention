"""Training-free eviction baselines: the no-eviction decoder reproduces the
native Transformer, and every policy holds SSA's readable budget (M + w + 1) * C at every step."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm.evaluate import greedy_generate
from needle_task.slm.kv_evict import POLICIES, EvictingDecoder, evicting_forward, evicting_greedy_generate
from needle_task.slm.models import LocalLM
from test_slm_models import tiny

BUDGET = dict(chunk=4, mem_chunks=2, window_chunks=1, pool=3)
R = (2 + 1 + 1) * 4


def model():
    torch.manual_seed(3)
    return LocalLM(tiny('transformer')).eval()


@pytest.mark.parametrize('length', [1, 4, 5, 23, 40])
def test_no_eviction_reproduces_native_logits_and_greedy(length):
    m, ids = model(), torch.randint(1, 32, (1, length))
    with torch.no_grad():
        torch.testing.assert_close(evicting_forward(m, ids, 'full', **BUDGET), m(ids), atol=1e-5, rtol=1e-5)
    args = dict(max_new_tokens=9, context_limit=64, device='cpu')
    assert torch.equal(evicting_greedy_generate(m, ids, policy='full', **args, **BUDGET)['sequences'],
                       greedy_generate(m, ids, **args)['sequences'])


@pytest.mark.parametrize('policy', [p for p in POLICIES if p != 'full'])
def test_budget_holds_every_step(policy):
    m, ids = model(), torch.randint(1, 32, (1, 37))
    with torch.no_grad():
        d = EvictingDecoder(m, policy, **BUDGET)
        logits = d.run(ids)
        for _ in range(20):
            assert d.pos.numel() <= R and torch.equal(d.pos, d.pos.sort().values)
            assert all(t.size(2) == d.pos.numel() for t in d.k + d.v)
            logits = d.run(logits.argmax(-1, keepdim=True))
        if policy in ('h2o', 'tova'):
            assert d.score.numel() == d.pos.numel()


def test_streaming_llm_keeps_sink_and_newest_chunks():
    m, ids = model(), torch.randint(1, 32, (1, 37))
    with torch.no_grad():
        d = EvictingDecoder(m, 'streaming_llm', **BUDGET)
        d.run(ids)
    # 37 tokens: chunks 0..8 complete, chunk 9 current; window = chunk 8; memory = sink 0 + chunk 7
    assert sorted(set((d.pos // 4).tolist())) == [0, 7, 8, 9]


def test_snapkv_selects_once_then_freezes_memory():
    m, ids = model(), torch.randint(1, 32, (1, 37))
    with torch.no_grad():
        d = EvictingDecoder(m, 'snapkv', **BUDGET)
        logits = d.run(ids)
        memory = sorted(set((d.pos // 4).tolist()) - {8, 9})
        assert len(memory) == 2 and max(memory) < 8
        for _ in range(12):
            logits = d.run(logits.argmax(-1, keepdim=True))
            assert sorted(set((d.pos // 4).tolist()))[:2] == memory
    with pytest.raises(ValueError):
        evicting_forward(m, ids, 'snapkv', **BUDGET)


@pytest.mark.parametrize('length', [5, 23, 40])
def test_windowed_transformer_decodes_exactly_without_eviction(length):
    torch.manual_seed(3); cfg = tiny('transformer'); cfg['reader']['attention_window'] = 6
    m, ids = LocalLM(cfg).eval(), torch.randint(1, 32, (1, length))
    with torch.no_grad():
        torch.testing.assert_close(evicting_forward(m, ids, 'full', **BUDGET), m(ids), atol=1e-5, rtol=1e-5)
    args = dict(max_new_tokens=9, context_limit=64, device='cpu')
    assert torch.equal(evicting_greedy_generate(m, ids, policy='full', **args, **BUDGET)['sequences'],
                       greedy_generate(m, ids, **args)['sequences'])


def test_rejects_windowed_eviction_and_unknown_policies():
    cfg = tiny('transformer'); cfg['reader']['attention_window'] = 8
    with pytest.raises(ValueError):
        EvictingDecoder(LocalLM(cfg), 'h2o')
    with pytest.raises(ValueError):
        EvictingDecoder(model(), 'quest')


def test_evaluator_full_policy_matches_default_and_records_policy(tmp_path):
    import json
    from needle_task.slm import evaluate
    from needle_task.slm.prepare import prepare_supervised_jsonl
    g = torch.Generator().manual_seed(0)
    def rows(task, n, answer):
        out = []
        for i in range(n):
            ids = torch.randint(1, 32, (30,), generator=g).tolist()
            out.append(dict(id=f'{task}{i}', task=task, input_ids=ids, labels=[-100]*(30-answer)+ids[30-answer:],
                            **({'query_indices': [29]} if task == 'mqar' else {})))
        return out
    m = model()
    for task, metric, length, answer in (('mqar', 'mqar_query_accuracy', 'fixed', 1),
                                          ('khop', 'khop_whole_sequence_exact', 'reference_length', 6)):
        (tmp_path/f'{task}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows(task, 4, answer)))
        data = tmp_path/task
        prepare_supervised_jsonl(tmp_path/f'{task}.jsonl', data, format='tokens', tokenizer_name='symbols',
                                 tokenizer_revision='v1', split='test', vocab_size=32)
        common = dict(metric=metric, max_new_tokens=answer, context_limit=64, device='cpu',
                      generation_length=length, include_predictions=True)
        base = evaluate.evaluate_prepared(m, data, **common)
        full = evaluate.evaluate_prepared(m, data, kv_eviction='full', **common)
        assert full['predictions'] == base['predictions'] and full['score'] == base['score']
        assert full['kv_eviction'] == dict(policy='full', chunk=16, mem_chunks=34, window_chunks=1, pool=7)
        assert 'kv_eviction' not in base
