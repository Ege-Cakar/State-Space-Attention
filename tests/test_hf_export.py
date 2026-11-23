"""The Llama export reproduces the LocalLM Transformer's logits, including a non-unit attention multiplier, and
refuses architectures Llama cannot express."""
from dataclasses import asdict, replace

import pytest
import torch

from needle_task.transformer import TransformerConfig
from needle_task.slm.models import make_model
from needle_task.slm.hf_export import llama_config, to_llama

BASE = TransformerConfig(vocab_size=64, max_seq_len=96, n_layers=2, d_model=32, n_heads=4, d_ff=48, dropout=0.,
                         rope_theta=500.0, attention_multiplier=1.7)


@pytest.mark.parametrize('multiplier', [1.0, 1.7])
def test_llama_logits_match(multiplier):
    torch.manual_seed(0)
    model = make_model(dict(architecture='transformer', reader=asdict(replace(BASE, attention_multiplier=multiplier)))).eval()
    for p in model.parameters():                       # non-trivial norms, so a swapped norm would show
        if p.ndim == 1: p.data.uniform_(0.5, 1.5)
    ids = torch.randint(0, 64, (2, 96))
    with torch.no_grad():
        ours, theirs = model(ids), to_llama(model)(ids).logits
    assert torch.allclose(ours, theirs, atol=1e-5), (ours - theirs).abs().max()


def test_llama_export_refuses_other_architectures():
    for change in (dict(attention_window=16), dict(input_conv_width=3), dict(attention_mode='norm_softmax')):
        with pytest.raises(ValueError): llama_config(replace(BASE, **change))
