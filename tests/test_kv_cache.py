"""KV-cache greedy decoding reproduces full-prefix
recompute for full-attention and windowed Transformers; GDN/HOLA are checked on GPU checkpoints."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm import evaluate
from needle_task.slm.evaluate import greedy_generate, resolve_generation_strategy
from needle_task.slm.kv_cache import kv_cache_greedy_generate
from needle_task.slm.models import LocalLM
from test_slm_models import tiny


def model(window=0, seed=3):
    torch.manual_seed(seed); cfg = tiny('transformer'); cfg['reader']['attention_window'] = window
    return LocalLM(cfg).eval()


@pytest.mark.parametrize('window', [0, 6])
@pytest.mark.parametrize('length', [1, 5, 23, 40])
def test_cache_reproduces_full_prefix_recompute(window, length):
    m, ids = model(window), torch.randint(1, 32, (1, length), generator=torch.Generator().manual_seed(length))
    args = dict(max_new_tokens=20, context_limit=64, device='cpu')
    cached = kv_cache_greedy_generate(m, ids, **args)
    assert torch.equal(cached['sequences'], greedy_generate(m, ids, **args)['sequences'])
    assert cached['strategy'] == 'kv_cache' and not m.training


def test_strategy_is_opt_in_and_refuses_ssa_and_mqar():
    m, ssa = model(), LocalLM(tiny('ssa')).eval()
    assert resolve_generation_strategy(m, 'khop_whole_sequence_exact') == 'full_prefix_recompute'
    assert resolve_generation_strategy(m, 'khop_whole_sequence_exact', 'kv_cache') == 'kv_cache'
    for bad in ((ssa, 'khop_whole_sequence_exact'), (m, 'mqar_query_accuracy')):
        with pytest.raises(ValueError):
            resolve_generation_strategy(*bad, 'kv_cache')
    with pytest.raises(ValueError):
        kv_cache_greedy_generate(ssa, torch.ones(1, 4, dtype=torch.long), max_new_tokens=2, context_limit=8, device='cpu')
    with pytest.raises(ValueError, match='context_limit'):
        kv_cache_greedy_generate(m, torch.ones(1, 7, dtype=torch.long), max_new_tokens=2, context_limit=8, device='cpu')


@pytest.mark.parametrize('window', [0, 6])
def test_evaluator_kv_cache_matches_default(tmp_path, window):
    from needle_task.slm.prepare import prepare_supervised_jsonl
    g = torch.Generator().manual_seed(0); rows = []
    for i in range(4):
        ids = torch.randint(1, 32, (30,), generator=g).tolist()
        rows.append(dict(id=f'khop{i}', task='khop', input_ids=ids, labels=[-100]*24+ids[24:]))
    (tmp_path/'khop.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    prepare_supervised_jsonl(tmp_path/'khop.jsonl', tmp_path/'khop', format='tokens', tokenizer_name='symbols',
                             tokenizer_revision='v1', split='test', vocab_size=32)
    m = model(window)
    common = dict(metric='khop_whole_sequence_exact', max_new_tokens=6, context_limit=64, device='cpu',
                  generation_length='reference_length', include_predictions=True)
    base = evaluate.evaluate_prepared(m, tmp_path/'khop', **common)
    cached = evaluate.evaluate_prepared(m, tmp_path/'khop', generation_strategy='kv_cache', **common)
    assert cached['predictions'] == base['predictions'] and cached['score'] == base['score']
    assert (cached['generation_strategy'], base['generation_strategy']) == ('kv_cache', 'full_prefix_recompute')
