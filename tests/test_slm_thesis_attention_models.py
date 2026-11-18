"""Trainable window semantics and evaluation agree with physical retained KV."""
import copy

import pytest
import torch

from needle_task.slm.thesis_attention_models import AttentionBaseline


def build(policy,window=None,sinks=None,capacity=None):
    return AttentionBaseline(policy=policy,window=window,sinks=sinks,capacity=capacity,
        tie_break='evict_low_index',vocab_size=19,pad_id=0,n_layers=2,d_model=16,
        n_heads=2,d_ff=24,dropout=0.,max_seq_len=64)


@pytest.mark.parametrize('window,sinks',[(1,0),(4,0),(4,2),(24,3)])
def test_window_training_graph_matches_physical_stream_and_grad_checkpoint(window,sinks):
    torch.manual_seed(17)
    model = build('swa_sinks',window,sinks).eval()
    ids = torch.randint(1,19,(3,19))
    adapter = model.adapter()
    expected = adapter.prefill(ids,adapter.new_cache(),return_all_logits=True)
    torch.testing.assert_close(model(ids),expected,atol=2e-7,rtol=2e-6)
    other = copy.deepcopy(model)
    model.train(); other.train()
    model(ids).square().mean().backward()
    other(ids,grad_checkpoint=True).square().mean().backward()
    for a,b in zip(model.parameters(),other.parameters()):
        assert a.grad is not None and torch.isfinite(a.grad).all()
        torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0)


def test_tova_trains_unchanged_full_reader_and_evaluates_causally():
    torch.manual_seed(4)
    model = build('tova',capacity=4)
    ids = torch.randint(1,19,(2,21))
    torch.testing.assert_close(model(ids),model.reader(ids),atol=0,rtol=0)
    model.eval()
    actual = model(ids)
    changed = ids.clone(); changed[:,13:] = torch.randint(1,19,(2,8))
    torch.testing.assert_close(actual[:,:13],model(changed)[:,:13],atol=0,rtol=0)
    with pytest.raises(RuntimeError,match='configuration'):
        build('tova',capacity=5).load_state_dict(model.state_dict())
