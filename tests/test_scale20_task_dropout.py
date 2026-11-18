"""Actual-task execution controls for dropout."""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from test_training_compatibility import ROOT, TOKEN, exact, run, scientific_state
from test_ssa_dropout import grads
from experiments.token_train import token_step
from needle_task.config import DataConfig
from needle_task.data import CharTokenizer, NeedleDataset, collate_examples
from needle_task.ssa_semi import build_semi_model
from needle_task.transformer import TransformerConfig, TransformerLM


def test_total_khop_parameter_count():
    tok = CharTokenizer(DataConfig(task='khop', payload_vocab_size=4))
    with torch.device('meta'):
        model, scorer = build_semi_model(vocab_size=tok.vocab_size, pad_id=tok.pad_id,
            n_layers=6, d_model=512, n_heads=8, d_ff=1376, chunk_size=8, mem_chunks=30,
            window_chunks=1, dropout=.1, scorer_dim=320, scorer_layers=2, max_seq_len=256)
        total = TransformerLM(TransformerConfig(tok.vocab_size, 256, 6, 576, 8, 1396, .1))
    ssa_params = sum(p.numel() for m in (model, scorer) for p in m.parameters())
    tx_params = sum(p.numel() for p in total.parameters())
    assert (ssa_params, tx_params) == (22_461_824, 22_457_088)
    assert abs(tx_params / ssa_params - 1) < .001


def stories(path):
    path.write_text('<|endoftext|>'.join(
        (f'A child saw a blue bird near the tree on day {i}. ' * 40) for i in range(30)))
    return path


@pytest.mark.parametrize('task', ['khop', 'lm_vt'])
def test_task_dropout_resume(tmp_path, task):
    if task == 'khop':
        config = '--task khop --context-length 100 --max-seq-len 256 --khop-k 0:16 --payload-vocab-size 4'
    else:
        corpus = stories(tmp_path/'stories.txt')
        config = (f'--task lm_vt --text-path {corpus} --context-length 256 --max-seq-len 512 '
                  '--num-pairs 4 --num-triggered 2 --key-length 3 --value-length 2 '
                  '--chain-length 1 --alias-query name --vt-lm-loss 1 --lm-split-docs '
                  '--lm-samples 0 --fresh-data --curriculum --stage-max-epochs 1 --language-stage-epochs 1')
    extra = ('--dropout .1 --trigger-mode rank --accept-alpha 0 --grad-checkpoint '
             '--anneal-frac .25 --anneal-soft-eval --anneal-distill-weight 1 '
             '--quest-shadow --quest-topk 2 --val-examples 4')
    full = run(ROOT, TOKEN, config, extra, tmp_path/'full', stop=4)
    run(ROOT, TOKEN, config, extra, tmp_path/'resume', stop=2)
    resumed = run(ROOT, TOKEN, config, extra, tmp_path/'resume', stop=4)
    exact(scientific_state(full), scientific_state(resumed))
    assert full['args']['dropout'] == .1 and full['args']['task'] == task
    assert all(torch.isfinite(p).all() for p in full['model_state_dict'].values())


@pytest.mark.parametrize('task', ['khop', 'lm_vt'])
@pytest.mark.parametrize('soft', [False, True])
def test_current_scale_task_dropout_gradients(tmp_path, task, soft):
    torch.manual_seed(2)
    cfg = DataConfig(task=task, train_examples=1, context_length=100 if task=='khop' else 1024,
        max_seq_len=256 if task=='khop' else 2048, khop_k=(0, 16), payload_vocab_size=4, num_pairs=16, num_triggered=4,
        key_length=3, value_length=2, chain_length=1, alias_query='name',
        text_path=str(stories(tmp_path/'stories.txt')), lm_split_docs=True)
    tok = CharTokenizer(cfg)
    batch = collate_examples([NeedleDataset(cfg, 'train', tok)[0]], tok.pad_id)
    ids, mask = batch['input_ids'], batch['answer_mask']
    assert ids.shape[1] == (206 if task=='khop' else 1024)
    model, scorer = build_semi_model(vocab_size=tok.vocab_size, pad_id=tok.pad_id,
        n_layers=6, d_model=512, n_heads=8, d_ff=1376, chunk_size=8, mem_chunks=30,
        window_chunks=1, dropout=.1, scorer_dim=320, scorer_layers=2, max_seq_len=cfg.max_seq_len)
    anneal = (.5, 1., 0., 1., None, False) if soft else None
    with sdpa_kernel(SDPBackend.MATH):
        rng = torch.get_rng_state()
        expected = token_step(model, scorer, ids, ste_centered=True, anneal=anneal)[0]
        F.cross_entropy(expected[:, :-1][mask[:, 1:]], ids[:, 1:][mask[:, 1:]]).backward()
        reader_grads, scorer_grads, after = grads(model), grads(scorer), torch.get_rng_state()
        model.zero_grad(set_to_none=True); scorer.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        actual = token_step(model, scorer, ids, ste_centered=True, anneal=anneal, grad_checkpoint=True)[0]
        F.cross_entropy(actual[:, :-1][mask[:, 1:]], ids[:, 1:][mask[:, 1:]]).backward()
        exact(expected, actual); exact(reader_grads, grads(model)); exact(scorer_grads, grads(scorer))
        exact(after, torch.get_rng_state())
        assert all(torch.isfinite(g).all() for gs in (reader_grads, scorer_grads) for g in gs.values() if g is not None)


def test_total_khop_dropout_gradients():
    torch.manual_seed(2)
    cfg = DataConfig(task='khop', train_examples=1, context_length=100,
                     max_seq_len=256, khop_k=(0,16), payload_vocab_size=4)
    tok = CharTokenizer(cfg)
    batch = collate_examples([NeedleDataset(cfg, 'train', tok)[0]], tok.pad_id)
    ids, mask = batch['input_ids'], batch['answer_mask']
    model = TransformerLM(TransformerConfig(tok.vocab_size, 256, 6, 576, 8, 1396, .1))
    with sdpa_kernel(SDPBackend.MATH):
        rng = torch.get_rng_state()
        expected = model(ids)
        F.cross_entropy(expected[:, :-1][mask[:, 1:]], ids[:, 1:][mask[:, 1:]]).backward()
        expected_grads, after = grads(model), torch.get_rng_state()
        model.zero_grad(set_to_none=True); torch.set_rng_state(rng)
        actual = model(ids, grad_checkpoint=True)
        F.cross_entropy(actual[:, :-1][mask[:, 1:]], ids[:, 1:][mask[:, 1:]]).backward()
        exact(expected, actual); exact(expected_grads, grads(model)); exact(after, torch.get_rng_state())
        assert all(g is not None and torch.isfinite(g).all() for g in expected_grads.values())
