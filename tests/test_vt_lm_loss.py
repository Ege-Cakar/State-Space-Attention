"""--vt-lm-loss: the added text LM term supervises exactly the non-answer, non-pad positions,
returns zero when none exist (lm_text stages), and never touches the answer loss."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from needle_task.train import causal_answer_loss, causal_text_loss, load_torch  # noqa: E402

load_torch()


def test_text_loss_covers_text_only():
    torch.manual_seed(0)
    B, T, V, PAD = 2, 8, 7, 0
    logits = torch.randn(B, T, V, requires_grad=True)
    ids = torch.randint(1, V, (B, T))
    ids[1, -2:] = PAD                                          # padded tail on row 1
    amask = torch.zeros(B, T, dtype=torch.bool)
    amask[:, 4:6] = True                                       # answer positions
    lt = causal_text_loss(logits, ids, amask, PAD)
    la = causal_answer_loss(logits, ids, amask)
    assert torch.isfinite(lt) and torch.isfinite(la) and not torch.allclose(lt, la)
    lt.backward()
    g = logits.grad
    # answer positions predict targets at 4..5, i.e. gradient rows 3..4 belong to the ANSWER
    # loss; the text loss must leave them zero, and must leave pad-target rows zero too
    assert g[:, 3:5].abs().sum() == 0, "text loss leaked into answer-predicting positions"
    assert g[1, -3:].abs().sum() == 0, "text loss leaked into pad-target positions"
    assert g[:, 0:3].abs().sum() > 0, "text positions received no gradient"


def test_zero_when_answer_covers_everything():
    B, T, V = 2, 6, 5
    logits = torch.randn(B, T, V, requires_grad=True)
    ids = torch.randint(1, V, (B, T))
    amask = torch.ones(B, T, dtype=torch.bool)                 # lm_text stages: all-answer mask
    lt = causal_text_loss(logits, ids, amask, 0)
    assert float(lt.detach()) == 0.0
    lt.backward()                                              # must be a valid graph node
    assert logits.grad.abs().sum() == 0


def test_text_loss_initializes_its_own_functional_import(monkeypatch):
    import torch.nn.functional as F
    import needle_task.train as train
    monkeypatch.setattr(train, "F", None)  # State of a fresh import without a curriculum.
    logits = torch.randn(2, 8, 97, requires_grad=True)
    ids = torch.arange(16).reshape(2, 8)
    mask = torch.zeros(2, 8, dtype=torch.bool); mask[:, -2:] = True
    actual = train.causal_text_loss(logits, ids, mask, 0)
    selected = ~mask[:, 1:] & ids[:, 1:].ne(0)
    reference = F.cross_entropy(logits[:, :-1][selected], ids[:, 1:][selected])
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0],
                               torch.autograd.grad(reference, logits)[0], rtol=0, atol=0)


if __name__ == "__main__":
    test_text_loss_covers_text_only()
    test_zero_when_answer_covers_everything()
    print("test_vt_lm_loss ok")
