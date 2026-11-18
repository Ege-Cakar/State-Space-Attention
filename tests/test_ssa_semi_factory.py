"""Exact old/new initialization, read, gradient, optimizer, and checkpoint contracts.

CPU: .venv/bin/python tests/test_ssa_semi_factory.py
CUDA (only on a GPU): ... tests/test_ssa_semi_factory.py --device cuda
"""
import argparse
import io
import itertools
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from needle_task.ssa import SSAConfig, SSAModel, SSABlock, Scorer, RMSNorm
from needle_task.ssa_parallel import TokenScorer
from needle_task.ssa_semi import build_semi_model
from experiments.token_train import build_optimizers, clip_gradients, token_step
from grpo_train import per_example_answer_loss


class LegacySSA(SSAModel):
    """Frozen copy of the legacy constructor; forward/scorer mathematics are unchanged."""
    def __init__(self, cfg):
        nn.Module.__init__(self)
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(SSABlock(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.scorer = Scorer(cfg)
        self.seg = nn.Parameter(torch.zeros(cfg.mem_chunks, cfg.d_model))
        self.sample_temp = 1.0
        self.apply(self._init)


def legacy_pair(cfg, device, **skw):
    model = LegacySSA(cfg).to(device)
    model.scorer = nn.Identity()
    return model, TokenScorer(cfg, **skw).to(device)


def exact(a, b):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.device == b.device
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=False)
    elif isinstance(a, dict):
        assert list(a) == list(b)
        for k in a:
            exact(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            exact(x, y)
    elif hasattr(a, "__dict__"):
        exact(vars(a), vars(b))
    else:
        assert a == b, (a, b)


def rng_states(device):
    return [torch.get_rng_state()] + ([torch.cuda.get_rng_state(device)] if device.type == "cuda" else [])


def paired(cfg, device, seed=2, **skw):
    torch.manual_seed(seed)
    old = legacy_pair(cfg, device, **skw)
    state = rng_states(device)
    torch.manual_seed(seed)
    new = build_semi_model(**asdict(cfg), device=device,
                           **{f"scorer_{k}": v for k, v in skw.items()})
    exact(state, rng_states(device))
    for a, b in zip(old, new):
        exact(a.state_dict(), b.state_dict())
        assert [(n, p.requires_grad) for n, p in a.named_parameters()] == [
            (n, p.requires_grad) for n, p in b.named_parameters()]
    assert not hasattr(new[0], "scorer")
    assert not any(isinstance(m, Scorer) for net in new for m in net.modules())
    ps = [p for net in new for p in net.parameters()]
    assert len(ps) == len({id(p) for p in ps})
    return old, new


def small_cfg(**kw):
    return SSAConfig(**(dict(vocab_size=43, pad_id=0, n_layers=2, d_model=32,
        n_heads=2, d_ff=64, chunk_size=4, mem_chunks=2, window_chunks=1,  # Flex requires head_dim >=16
        max_seq_len=128, dropout=0.0) | kw))


def test_initialization(device=torch.device("cpu")):
    previous_dtype = torch.get_default_dtype()
    try:
        for dtype, seed, mode, layers in itertools.product(
                (torch.float32, torch.float64), (0, 2, 10000000), ("original", "reindex"), (0, 1, 2)):
            torch.set_default_dtype(dtype)
            paired(small_cfg(position_mode=mode, score_norm=True, score_ema=.7),
                   device, seed, dim=16, layers=layers, age_gain=.2, pos_feats=True)
        torch.set_default_dtype(torch.float32)
        for C, M, w, bias in ((1, 1, 0, False), (4, 3, 2, True), (8, 30, 1, False)):
            paired(small_cfg(chunk_size=C, mem_chunks=M, window_chunks=w, seg_bias=bias), device)
        # The legacy sequential constructor also retains its original RNG and full state.
        for seed in (0, 2):
            torch.manual_seed(seed); old = LegacySSA(small_cfg()); state = torch.get_rng_state()
            torch.manual_seed(seed); new = SSAModel(small_cfg())
            exact(old.state_dict(), new.state_dict()); exact(state, torch.get_rng_state())
    finally:
        torch.set_default_dtype(previous_dtype)


def test_reads_updates_and_resume(device=torch.device("cpu")):
    modes = [{}, {"anneal": (.4, .3, 0., 1., None, False)}, {"sample_temp": .8},
             {"read_ste": False}, {"detach_scorer_emb": True}, {"grad_checkpoint": True}]
    for position, opts, split in itertools.product(("original", "reindex"), modes, (False, True)):
        print(f"CASE reads position={position} options={opts} split_opt={split}", flush=True)
        old, new = paired(small_cfg(position_mode=position), device, dim=16, layers=2)
        cfg = SimpleNamespace(lr=1e-3, weight_decay=.01, split_opt=split)
        optimizers = [build_optimizers(cfg, *pair, None, False) for pair in (old, new)]
        ids = torch.arange(2 * 37, device=device).reshape(2, 37) % 42 + 1
        mask = torch.zeros_like(ids, dtype=torch.bool); mask[:, 17::3] = True
        if position == "reindex" and "anneal" in opts:
            errors = []
            for pair in (old, new):
                try:
                    token_step(*pair, ids, **opts)
                except ValueError as e:
                    errors.append(str(e))
            assert errors == ["forward_annealed reads at original rope positions only"] * 2
            continue
        for step in range(3):
            records = []
            for pair, opts_ in zip((old, new), optimizers):
                for opt in opts_:
                    opt.zero_grad(set_to_none=True)
                torch.manual_seed(100 + step)
                out = token_step(*pair, ids, return_scores=True, return_behavior=True, **opts)
                loss = per_example_answer_loss(out[0], ids, mask).mean()
                loss.backward()
                grads = {f"{i}.{n}": None if p.grad is None else p.grad.clone()
                         for i, net in enumerate(pair) for n, p in net.named_parameters()}
                norms = clip_gradients(*pair, split, .4, .7)
                for opt in opts_:
                    opt.step()
                records.append((out, loss.detach(), grads, norms, rng_states(device)))
            exact(*records)
            for a, b in zip(old, new):
                exact(a.state_dict(), b.state_dict())
            exact([o.state_dict() for o in optimizers[0]], [o.state_dict() for o in optimizers[1]])
        # Both checkpoint directions are strict, including optimizer ordering and moments.
        payload = io.BytesIO()
        torch.save({"model": old[0].state_dict(), "scorer": old[1].state_dict(),
                    "optimizers": [o.state_dict() for o in optimizers[0]]}, payload)
        payload.seek(0); saved = torch.load(payload, map_location=device, weights_only=True)
        new[0].load_state_dict(saved["model"], strict=True)
        new[1].load_state_dict(saved["scorer"], strict=True)
        for opt, state in zip(optimizers[1], saved["optimizers"]):
            opt.load_state_dict(state)
        for a, b in zip(old, new):
            a.load_state_dict(b.state_dict(), strict=True)


def test_dropout_and_no_eviction(device=torch.device("cpu")):
    # Positive reader dropout is new behavior, covered by test_ssa_dropout.py.
    for mem, length in ((30, 13), (2, 4)):
        old, new = paired(small_cfg(mem_chunks=mem), device, dim=16)
        ids = torch.arange(length, device=device)[None] % 42 + 1
        for training in (False, True):
            result = []
            for model, scorer in (old, new):
                model.train(training); scorer.train(training); torch.manual_seed(999)
                result.append(token_step(model, scorer, ids, want_h=True, return_scores=True))
            exact(*result)


def test_scale_counts():
    # Meta tensors check full production shapes without allocating model weights.
    with torch.device("meta"):
        for vocab, expected in ((43, 22472064), (97, 22499712), (8192, 26644352)):
            cfg = SSAConfig(vocab_size=vocab, n_layers=6, d_model=512, n_heads=8,
                            d_ff=1376, chunk_size=8, mem_chunks=30, window_chunks=1)
            reader, scorer = build_semi_model(**asdict(cfg), scorer_dim=320, scorer_layers=2)
            total = sum(p.numel() for net in (reader, scorer) for p in net.parameters())
            assert total == expected
            assert sum(p.numel() for p in Scorer(cfg).parameters()) == 3180544


def main():
    p = argparse.ArgumentParser(); p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    device = torch.device(p.parse_args().device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; GPU coverage must not silently pass")
    cfg = small_cfg()
    assert cfg.d_model % cfg.n_heads == 0 and cfg.d_model // cfg.n_heads >= 16
    print(f"ENV python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.version.cuda} "
          f"device={device} head_dim={cfg.d_model // cfg.n_heads}", flush=True)
    if device.type == "cuda":
        print(f"GPU {torch.cuda.get_device_name(device)}", flush=True)
    torch.set_num_threads(1)
    for test in (test_initialization, test_reads_updates_and_resume, test_dropout_and_no_eviction):
        test(device); print(f"PASS {test.__name__} ({device})", flush=True)
    test_scale_counts(); print("PASS test_scale_counts (meta)")


if __name__ == "__main__":
    main()
