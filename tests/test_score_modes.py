"""Score modes 'entry' (contextual scoring, no rescoring) and 'chunk' (non-contextual scoring):
the two scorer arms of the component ablations. Each chunk is scored once, when it leaves the
window, and keeps that score in every decision, slate softmax, and gradient."""
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.token_train import token_step
from needle_task.slm.cached_decode import CachedDecoder
from needle_task.slm.evaluate import _forward
from needle_task.slm.models import LocalLM
from needle_task.ssa import SSAConfig
from needle_task.ssa_parallel import (TokenScorer, checkpointed_batched_scorer, chunk_scores,
                                      entry_slate_scores, frozen_features, sweep_decisions)

M, W, C, D = 3, 1, 2, 8


def scorer(mode):
    torch.manual_seed(0)
    cfg = SSAConfig(vocab_size=11, max_seq_len=64, n_layers=1, d_model=D, n_heads=2, d_ff=16,
                    dropout=0., chunk_size=C, mem_chunks=M, window_chunks=W)
    return TokenScorer(cfg, dim=8, layers=2, mode=mode), cfg


def sequential(s, feats):
    """The definition, one row at a time: score each chunk once as it leaves the window
    (against the residents of that moment), keep the score, evict the lowest stored score."""
    out = []
    for f in feats.split(1):
        res, table, slates, drops = [], {}, [], []
        for k in range(W, f.size(1)):
            j = k - W
            table[j] = (chunk_scores(s, f[:, j:j + 1])[0, 0] if s.mode == 'chunk' else
                        s(f[:, res], f[:, j:j + 1], f[:, j + 1:k + 1], cand_seg=True)[0, -1])
            if len(res) < M:
                res.append(j)
                continue
            slate = res + [j]
            scores = torch.stack([table[i] for i in slate])
            drop = int(scores.argmin())
            slates.append((slate, scores)); drops.append(slate[drop])
            res = slate[:drop] + slate[drop + 1:]
        out.append((slates, drops))
    return out


@pytest.mark.parametrize('mode', ['entry', 'chunk'])
def test_sweep_scores_and_gradients_match_definition(mode):
    s, cfg = scorer(mode)
    feats = torch.randn(2, 10, C, D, requires_grad=True)
    mem = sweep_decisions(s, feats.detach(), 10, cfg)
    got = entry_slate_scores(s, feats, mem, cfg)
    ref = sequential(s, feats)
    for b, (slates, drops) in enumerate(ref):
        assert mem.decisions[b].tolist() == drops
        assert mem.cands[b].tolist() == [slate for slate, _ in slates]
        torch.testing.assert_close(got[b], torch.stack([scores for _, scores in slates]))
    weights = torch.randn_like(got)
    params = [feats, *s.parameters()]
    expected = sum((torch.stack([sc for _, sc in slates]) * weights[b]).sum()
                   for b, (slates, _) in enumerate(ref))
    for a, e in zip(torch.autograd.grad((got * weights).sum(), params, allow_unused=True),
                    torch.autograd.grad(expected, params, allow_unused=True)):
        if a is None or e is None:
            assert a is None and e is None
        else:
            torch.testing.assert_close(a, e)
    torch.testing.assert_close(entry_slate_scores(s, feats, mem, cfg, checkpointed_batched_scorer), got)


def test_candidate_segment_is_a_noop_on_full_slates():
    s, _ = scorer('rescore')
    res, cand, win = torch.randn(2, M, C, D), torch.randn(2, 1, C, D), torch.randn(2, W, C, D)
    assert torch.equal(s(res, cand, win, cand_seg=True), s(res, cand, win))


def test_invalid_modes_rejected():
    _, cfg = scorer('rescore')
    for kwargs in (dict(mode='bogus'), dict(mode='entry', pos_feats=True), dict(mode='chunk', age_gain=1.)):
        with pytest.raises(ValueError):
            TokenScorer(cfg, **kwargs)


def model(mode):
    torch.manual_seed(17)
    cfg = SSAConfig(vocab_size=31, max_seq_len=200, n_layers=2, d_model=16, n_heads=2, d_ff=24,
                    dropout=.1, chunk_size=3, mem_chunks=2, window_chunks=1, seg_bias=False)
    return LocalLM(dict(architecture='ssa', reader=asdict(cfg),
                        scorer=dict(dim=8, layers=1, age_gain=0., pos_feats=False, mode=mode))).eval()


@pytest.mark.parametrize('mode', ['entry', 'chunk'])
def test_token_step_trains_on_entry_scores(mode):
    m = model(mode).train()
    ids = torch.randint(1, 31, (2, 27))
    out = token_step(m.reader, m.scorer, ids, return_scores=True)
    feats = frozen_features(m.reader, ids, 'tokens')
    torch.testing.assert_close(out[4].permute(1, 0, 2), entry_slate_scores(m.scorer, feats, out[1], m.reader.cfg))


@pytest.mark.parametrize('mode', ['entry', 'chunk'])
@pytest.mark.parametrize('length', [2, 4, 23, 24, 25])
def test_cached_decoder_matches_native(mode, length):
    m = model(mode)
    ids = torch.randint(1, 31, (2, length))
    with torch.no_grad():
        cache = CachedDecoder(m)
        actual = cache.prefill(ids)
        for _ in range(11):
            expected = _forward(m, ids, torch.ones_like(ids))[:, -1]
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            token = expected.argmax(-1, keepdim=True)
            ids = torch.cat([ids, token], 1)
            actual = cache.step(token)


@pytest.mark.parametrize('mode', ['entry', 'chunk'])
def test_finetuning_with_recovery_distillation_and_resume(tmp_path, mode):
    """The 400M trainer end to end on a tiny SSA fine-tune (answers after a retainable past):
    soft phase with distillation, hard phase with recovery, and an interrupted resume that
    reproduces the uninterrupted run exactly."""
    import copy
    from experiments.token_train import parse_args
    from needle_task.slm.data import write_corpus, write_examples
    from needle_task.slm.train import train
    from test_slm_train import run_config, ssa_policy
    write_corpus(tmp_path/'data', [list(range(32))*4], vocab_size=32, provenance={})
    cfg = run_config(tmp_path, 'ssa'); cfg.update(context=16, total_tokens=100, global_batch_tokens=32)
    cfg['model']['scorer']['mode'] = mode
    cfg['ssa_training'] = ssa_policy()
    train(cfg, tmp_path/'pretrain', device='cpu')
    ft = copy.deepcopy(cfg); ft.update(stage='finetune', family='mkvt', max_steps=10, total_tokens=None,
                                       data=str(tmp_path/'ft'))
    g = torch.Generator().manual_seed(0)
    rows = [torch.randint(1, 32, (16,), generator=g).tolist() for _ in range(40)]
    write_examples(ft['data'], [dict(input_ids=r, labels=[-100]*12 + r[12:]) for r in rows],
                   vocab_size=32, provenance={})
    args = vars(parse_args([]))
    args.update(recovery_defer=2, recovery_warmup=0, recovery_liveness_epochs=0, trigger_mode='rank',
                recovery_frac=.5, search_rows=4, recovery_weight=1., detach_scorer_emb=False)
    ft['ssa_training']['recovery'] = args
    init = tmp_path/'pretrain/latest.pt'
    full = train(ft, tmp_path/'full', device='cpu', init_checkpoint=init)
    assert {row['phase'] for row in full['history']} == {'soft', 'hard'}
    assert any(row['distillation_microbatches'] for row in full['history'] if row['phase'] == 'soft')
    assert sum(row['buffered_rows'] for row in full['history']) > 0
    train(ft, tmp_path/'cut', device='cpu', init_checkpoint=init, stop_after=5)
    again = train(ft, tmp_path/'cut', device='cpu', resume=True)
    for k, v in full['model'].items():
        torch.testing.assert_close(v, again['model'][k], rtol=0, atol=0)
