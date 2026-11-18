"""Input convolution option of the Transformer."""
import sys
from dataclasses import replace

import pytest
import torch
from needle_task.transformer import TransformerConfig, TransformerLM
from test_training_compatibility import ROOT, exact

sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


def test_conv_option_is_off_by_default_causal_and_block_init_preserving():
    base = TransformerConfig(97, 256, 2, 32, 2, 64, 0.)
    torch.manual_seed(0); plain = TransformerLM(base)
    torch.manual_seed(0); conv = TransformerLM(replace(base, input_conv_width=4))
    assert plain.conv is None and not any(k.startswith('conv.') for k in plain.state_dict())
    exact({k: v for k, v in conv.state_dict().items() if not k.startswith('conv.')}, plain.state_dict())
    assert sum(p.numel() for p in conv.parameters()) == sum(p.numel() for p in plain.parameters()) + 32 * 4
    ids = torch.randint(0, 97, (2, 20))
    changed = ids.clone(); changed[:, 10:] = (changed[:, 10:] + 1) % 97
    conv.eval()
    with torch.no_grad():
        assert torch.equal(conv(ids)[:, :10], conv(changed)[:, :10])
        assert not torch.equal(conv(ids)[:, 10:], conv(changed)[:, 10:])
