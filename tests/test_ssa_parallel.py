"""Equivalence checks for the parallel SSA substrate (needle_task/ssa_parallel.py):
the masked parallel forward, Jacobi mask iteration, and two-pass training gradients
must reproduce the sequential chunk loop exactly (same weights, same mask)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from needle_task.ssa import SSAConfig, SSAModel
from needle_task.ssa_parallel import (Membership, batched_scorer, checkpointed_batched_scorer,
                                      decide_from, decide_oracle, decide_recency, forward_parallel,
                                      n_chunks, replay, solve_mask, sweep_decisions, training_pass)


def tiny(mode="original", dtype=torch.float32):
    cfg = SSAConfig(vocab_size=16, pad_id=0, max_seq_len=64, n_layers=2, d_model=32,
                    n_heads=4, d_ff=64, dropout=0.0, chunk_size=4, mem_chunks=4, window_chunks=2,
                    position_mode=mode)
    return SSAModel(cfg).to(dtype), cfg


def seq_decisions(sel_d, sel_ids, C):
    """Dropped chunk id per step from the sequential return_select output."""
    drop = sel_d.argmax(-1)                                   # argmax d == argmin scores
    return (sel_ids.gather(-1, drop[..., None]).squeeze(-1) // C).permute(1, 0)   # [B, E]


def make(mode, dtype=torch.float32, B=3, L=48, seed=0):
    torch.manual_seed(seed)
    model, cfg = tiny(mode, dtype)
    ids = torch.randint(1, cfg.vocab_size, (B, L))
    return model, cfg, ids


def test_fixed_mask_forward(mode="original", dtype=torch.float32, tol=None):
    model, cfg, ids = make(mode, dtype)
    tol = tol or (dict(atol=1e-4, rtol=1e-4) if dtype == torch.float32 else dict(atol=1e-9, rtol=1e-9))
    logits_seq, sel_d, sel_ids = model(ids, return_select=True)
    trace = model.mem_trace(ids)                              # [T, B, M] token starts, -1 empty
    mem = replay(ids.size(0), n_chunks(ids.size(1), cfg.chunk_size), cfg, ids.device,
                 decide_from(seq_decisions(sel_d, sel_ids, cfg.chunk_size)))
    starts = torch.where(mem.valid[None], mem.residents * cfg.chunk_size, torch.full_like(mem.residents, -1))
    assert torch.equal(starts.permute(1, 0, 2), trace), "bookkeeping replay != sequential memory trace"
    logits_par = forward_parallel(model, ids, mem)
    torch.testing.assert_close(logits_par, logits_seq, **tol)
    print(f"[{mode}/{dtype}] fixed-mask forward equivalence ok (E={mem.E})")


def test_query_tiled_attention(mode="original", device="cpu"):
    """Query tiling must preserve full-key softmax values and post-softmax STE gradients."""
    model, cfg, ids = make(mode, torch.float64, B=3, L=48)
    model, ids = model.to(device), ids.to(device)
    mem = replay(ids.size(0), n_chunks(ids.size(1), cfg.chunk_size), cfg, ids.device,
                 decide_recency(cfg.chunk_size))
    tol = 1e-12 if device == "cpu" else 1e-9
    full = forward_parallel(model, ids, mem, use_flex=False, max_query_batch_steps=10_000)
    tiled = forward_parallel(model, ids, mem, use_flex=False, max_query_batch_steps=ids.size(0))
    torch.testing.assert_close(tiled, full, atol=tol, rtol=tol)

    params = [p for n, p in model.named_parameters() if not n.startswith("scorer.")]
    def run(limit):
        raw = torch.zeros(ids.size(0), mem.residents.size(1), cfg.mem_chunks,
                          dtype=torch.float64, device=ids.device, requires_grad=True)
        w = raw + (1 - raw).detach()                           # forward one; gradient one
        logits = forward_parallel(model, ids, mem, ste_w=w, use_flex=False,
                                  max_query_batch_steps=limit)
        return logits, torch.autograd.grad(logits.square().mean(), (raw, *params))

    full, gf = run(10_000); tiled, gt = run(ids.size(0))       # B*query bound == B -> one chunk/tile
    torch.testing.assert_close(tiled, full, atol=tol, rtol=tol)
    for a, b in zip(gt, gf):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    print(f"[{mode}/{device}] query-tiled gather attention exact (T={mem.residents.size(1)}, tile=1)")


def test_convergence(mode="original"):
    model, cfg, ids = make(mode)
    _, sel_d, sel_ids = model(ids, return_select=True)
    dec_seq = seq_decisions(sel_d, sel_ids, cfg.chunk_size)
    for sweep in ("jacobi", "gs"):                            # both decision-channel rules must reach
        mem, drifts = solve_mask(model, ids, "conv", sweep=sweep)   # the exact sequential fixed point
        assert torch.equal(mem.decisions, dec_seq), \
            f"[{sweep}] converged decisions differ from sequential\n{mem.decisions}\n{dec_seq}"
        assert drifts[-1] == 0.0 and len(drifts) <= mem.E + 1
        print(f"[{mode}/{sweep}] converged to the sequential mask in {len(drifts)} sweeps (E={mem.E}), drift {drifts}")


def test_gradient_equivalence(mode="original", dtype=torch.float64):
    """FIRST-ORDER STE equivalence. Sequential autograd additionally carries a second-order
    STE self-interaction (scores <- scorer-input hiddens <- earlier gates) that the two-pass
    graph cannot represent (ste_w is downstream of scores): measured ~1e-7 relative on scorer
    grads at init, ~1e-4 at trained weights, machine-zero on backbone reads. The atol below
    absorbs it at init scale -- this test certifies the first-order term, not all orders."""
    model, cfg, ids = make(mode, dtype)
    tol = dict(atol=1e-9, rtol=1e-7) if dtype == torch.float64 else dict(atol=1e-4, rtol=1e-3)

    def loss_of(logits):
        return F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))

    logits_seq, sel_d, sel_ids = model(ids, return_select=True)
    loss_of(logits_seq).backward()
    g_seq = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()

    mem = replay(ids.size(0), n_chunks(ids.size(1), cfg.chunk_size), cfg, ids.device,
                 decide_from(seq_decisions(sel_d.detach(), sel_ids, cfg.chunk_size)))
    logits_par, _, _ = training_pass(model, ids, mem, ste="coupled")
    loss_of(logits_par).backward()
    for n, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0 or "scorer" not in n, f"no grad reached {n}"
        torch.testing.assert_close(p.grad, g_seq[n], **tol, msg=lambda m: f"grad mismatch at {n}: {m}")
    model.zero_grad()                                          # grad checkpointing must not change gradients
    logits_ck, _, _ = training_pass(model, ids, mem, ste="coupled", grad_checkpoint=True)
    loss_of(logits_ck).backward()
    for n, p in model.named_parameters():
        torch.testing.assert_close(p.grad, g_seq[n], **tol, msg=lambda m: f"checkpointed grad mismatch at {n}: {m}")
    print(f"[{mode}/{dtype}] gradient equivalence ok over {len(g_seq)} params (incl. scorer + seg; + checkpointed)")


def test_oracle_and_recency(mode="original"):
    model, cfg, ids = make(mode)
    T = n_chunks(ids.size(1), cfg.chunk_size)
    ok = torch.tensor([[12], [8], [-1]])                      # protect chunk 3 / 2 / nothing
    trace = model.mem_trace(ids, oracle_keep=ok)
    mem = replay(ids.size(0), T, cfg, ids.device, decide_oracle(ok, cfg.chunk_size))
    starts = torch.where(mem.valid[None], mem.residents * cfg.chunk_size, torch.full_like(mem.residents, -1))
    assert torch.equal(starts.permute(1, 0, 2), trace), "oracle replay != sequential oracle trace"
    logits_seq = model(ids, oracle_keep=ok)
    torch.testing.assert_close(forward_parallel(model, ids, mem), logits_seq, atol=1e-4, rtol=1e-4)

    object.__setattr__(model.cfg, "evict_mode", "recency")
    logits_seq, trace = model(ids, return_trace=True)
    mem = replay(ids.size(0), T, cfg, ids.device, decide_recency(cfg.chunk_size))
    starts = torch.where(mem.valid[None], mem.residents * cfg.chunk_size, torch.full_like(mem.residents, -1))
    assert torch.equal(starts.permute(1, 0, 2), trace), "recency replay != sequential recency trace"
    torch.testing.assert_close(forward_parallel(model, ids, mem), logits_seq, atol=1e-4, rtol=1e-4)
    object.__setattr__(model.cfg, "evict_mode", "learned")
    print(f"[{mode}] oracle + recency mask equivalence ok")


def test_generation_mask_reuse(mode="original"):
    """Membership rows depend only on COMPLETE chunks, so a decode step can reuse the prompt's
    converged mask until it opens a new chunk: greedy decode with within-chunk reuse and
    boundary-only re-solves must match re-solving at every step."""
    model, cfg, ids = make(mode)
    a = b = ids[:, :19]                                       # mid-chunk prompt (T=5 at C=4)
    mem = solve_mask(model, a, "conv")[0]
    for _ in range(8):                                        # crosses chunk boundaries at L=21, 25
        la = forward_parallel(model, a, mem)
        a = torch.cat([a, la[:, -1].argmax(-1, keepdim=True)], 1)
        if n_chunks(a.size(1), cfg.chunk_size) > mem.residents.size(1):
            mem = solve_mask(model, a, "conv")[0]
        lb = forward_parallel(model, b, solve_mask(model, b, "conv")[0])
        b = torch.cat([b, lb[:, -1].argmax(-1, keepdim=True)], 1)
        torch.testing.assert_close(la, lb, atol=1e-5, rtol=1e-5)
        assert torch.equal(a, b), "decode diverged: reused mask != per-step re-solve"
    print(f"[{mode}] generation mask-reuse ok (8 tokens, boundary-only re-solves)")


def test_oracle_forward_matches_sequential():
    """The oracle-mask parallel forward (warmup path) still matches the sequential oracle branch."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from parallel_train import oracle_forward
    from grpo_train import per_example_answer_loss

    model, cfg, ids = make("original")
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -8:] = True
    starts = torch.arange((amask[0].nonzero()[0, 0].item() - 1) // cfg.chunk_size) * cfg.chunk_size
    l_seq = per_example_answer_loss(model(ids[:1].expand(len(starts), -1), oracle_keep=starts.view(-1, 1)),
                                    ids[:1].expand(len(starts), -1), amask[:1].expand(len(starts), -1))
    l_par = per_example_answer_loss(oracle_forward(model, ids[:1].expand(len(starts), -1), starts.view(-1, 1)),
                                    ids[:1].expand(len(starts), -1), amask[:1].expand(len(starts), -1))
    torch.testing.assert_close(l_par, l_seq, atol=1e-4, rtol=1e-4)
    print(f"oracle forward matches sequential ok ({len(starts)} rows)")


def test_mask_edit_search():
    """The mask-edit counterfactual: (1) every edited trajectory equals the live one with exactly
    one substitution (candidate in, one worst-scored chunk out) and keeps the candidate resident
    to the end; (2) the tiled recovery_search reproduces a per-row non-tiled reference."""
    import argparse as ap
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from parallel_train import recovery_credit, recovery_search, edited_decisions
    from grpo_train import per_example_answer_loss

    model, cfg, ids = make("original")
    B, L = ids.shape
    C = cfg.chunk_size
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -8:] = True
    args = ap.Namespace(recovery_trigger=0.0, recovery_accept=1.02, recovery_max=8, credit_step="both",
                        search_rows=5)                                       # small rows: force chunking
    mem, _ = solve_mask(model, ids, "conv")
    logits, sel_d, sel_ids, sel_scores = training_pass(model, ids, mem, return_scores=True)
    base = per_example_answer_loss(logits, ids, amask).detach()

    d_cpu, ids_cpu = sel_d.detach().cpu(), sel_ids.cpu() // C

    def edit_fn(b, cand_chunks):
        ranked = ids_cpu[:, b, :].gather(1, d_cpu[:, b, :].argsort(1, descending=True))
        decs = edited_decisions(mem.decisions[b].cpu(), ranked, cand_chunks.cpu())
        return replay(len(cand_chunks), mem.residents.size(1), cfg, torch.device("cpu"), decide_from(decs))

    T = mem.residents.size(1)
    for b in range(B):                                                       # (1) single-substitution invariant
        dropped = set(mem.decisions[b].tolist())
        cands = torch.tensor(sorted(dropped))                                # every live-dropped chunk
        edit = edit_fn(b, cands)
        for r, c in enumerate(cands.tolist()):
            for k in range(T):
                live = set(mem.residents[b, k][mem.valid[k]].tolist())
                ed = set(edit.residents[r, k][edit.valid[k]].tolist())
                assert ed - live <= {c} and len(live - ed) <= 1, f"substitution invariant broken at b={b} c={c} k={k}"
            for k in range(c + cfg.window_chunks + 1, T):     # protected from its window-exit onward
                assert c in set(edit.residents[r, k][edit.valid[k]].tolist()), \
                    f"candidate {c} evicted at step {k} despite protection"

    nt, accepted, _, _ = recovery_search(model, ids, amask, base, mem, C, args, ids.device, edit_fn)
    expect = []; expect_all = []                                              # (2) per-row reference
    w = cfg.window_chunks
    for b in range(B):
        ans = amask[b].nonzero()
        kstar, k_end = (int(ans[0, 0]) - 1) // C, min(int(ans[-1, 0]) // C, T - 1)
        starts = torch.arange(kstar) * C
        resident = mem.residents[b, k_end][mem.valid[k_end]] * C
        starts = starts[(starts < (k_end - w) * C) & ~torch.isin(starts, resident)]
        losses = [float(per_example_answer_loss(
            forward_parallel(model, ids[b:b + 1], edit_fn(b, torch.tensor([int(s) // C]))),
            ids[b:b + 1], amask[b:b + 1]).detach()) for s in starts]
        j = losses.index(min(losses))
        if losses[j] < args.recovery_accept * float(base[b]):
            expect.append((b, int(starts[j])))
        expect_all.extend((b, int(s)) for s, loss in zip(starts, losses)
                          if loss < args.recovery_accept * float(base[b]))
    assert sorted((b, c) for b, c, _ in accepted) == sorted(expect), \
        f"tiled search != reference: {accepted} vs {expect}"   # worst-first order since 2026-08-03
    args.multi_positive_recovery = True
    events_all = {}
    _, accepted_all, _, _ = recovery_search(
        model, ids, amask, base, mem, C, args, ids.device, edit_fn, events=events_all)
    assert sorted((b, c) for b, c, _ in accepted_all) == sorted(expect_all)   # worst-first order
    assert events_all["candidate_diag"]["passing"] == len(expect_all)
    # credit path smoke: gradients reach the scorer through the accepted pushes
    model.zero_grad()
    events = {}
    L_rec, _, nr, _, _ = recovery_credit(model, ids, amask, base, sel_d, sel_ids, C, args, ids.device,
                                         mem, events=events, sel_scores=sel_scores)
    if nr:
        cd = events["credit_diag"]
        assert cd["occurrences"] > 0 and 0 <= cd["realized"] <= cd["occurrences"]
        assert cd["rank_sum"] >= cd["occurrences"] and math.isfinite(cd["pdrop_sum"] + cd["margin_sum"])
        L_rec.backward()
        assert model.scorer.head.weight.grad is not None
    print(f"mask-edit search ok (invariant on {B} examples, tiled==reference, accepted={len(accepted)})")


def test_multi_positive_split():
    """--multi-positive-heads splits the two consumers of one search: events["accepted"]
    (InfoNCE positives / trigger label / trust EMA) takes every verified-passing candidate while
    the RETURNED list (scorer credit) keeps the single best. Both flags off is bit-exact with
    single-best; --multi-positive-recovery still means both lists get everything."""
    import argparse as ap
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from parallel_train import recovery_search, edited_decisions
    from grpo_train import per_example_answer_loss

    model, cfg, ids = make("original")
    B, C = ids.size(0), cfg.chunk_size
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -8:] = True
    flags = dict(recovery_trigger=0.0, recovery_accept=1.02, recovery_max=8, search_rows=5)
    mem, _ = solve_mask(model, ids, "conv")
    logits, sel_d, sel_ids = training_pass(model, ids, mem)
    base = per_example_answer_loss(logits, ids, amask).detach()
    d_cpu, ids_cpu = sel_d.detach().cpu(), sel_ids.cpu() // C

    def edit_fn(b, cand_chunks):
        ranked = ids_cpu[:, b, :].gather(1, d_cpu[:, b, :].argsort(1, descending=True))
        decs = edited_decisions(mem.decisions[b].cpu(), ranked, cand_chunks.cpu())
        return replay(len(cand_chunks), mem.residents.size(1), cfg, torch.device("cpu"), decide_from(decs))

    T, w = mem.residents.size(1), cfg.window_chunks
    expect = []; expect_all = []                              # per-row reference, as test_mask_edit_search
    for b in range(B):
        ans = amask[b].nonzero()
        kstar, k_end = (int(ans[0, 0]) - 1) // C, min(int(ans[-1, 0]) // C, T - 1)
        starts = torch.arange(kstar) * C
        resident = mem.residents[b, k_end][mem.valid[k_end]] * C
        starts = starts[(starts < (k_end - w) * C) & ~torch.isin(starts, resident)]
        losses = [float(per_example_answer_loss(
            forward_parallel(model, ids[b:b + 1], edit_fn(b, torch.tensor([int(s) // C]))),
            ids[b:b + 1], amask[b:b + 1]).detach()) for s in starts]
        accept = flags["recovery_accept"] * float(base[b])
        j = losses.index(min(losses))
        if losses[j] < accept:
            expect.append((b, int(starts[j])))
        expect_all.extend((b, int(s)) for s, loss in zip(starts, losses) if loss < accept)
    rows = lambda lst, b: sum(bb == b for bb, _ in lst)
    multi = {b for b, _ in expect_all if rows(expect_all, b) > 1}
    assert multi, "fixture must produce at least one multi-positive row"

    def run(**extra):
        ev = {}
        credit = recovery_search(model, ids, amask, base, mem, C, ap.Namespace(**flags, **extra),
                                 ids.device, edit_fn, events=ev)[1]
        # sorted: events arrive worst-loss-first since the cap fix (2026-08-03); the CONTENT
        # is what the split contract pins, not the row order
        return sorted((b, c) for b, c, _ in credit), sorted((b, c) for b, c, _ in ev["accepted"])

    expect, expect_all = sorted(expect), sorted(expect_all)
    off = run()
    assert off == (expect, expect), f"flags off must stay single-best on both sides: {off}"
    head = run(multi_positive_heads=True)
    assert head == (expect, expect_all), f"heads-only split broken: {head}"
    assert all(rows(head[0], b) == 1 < rows(head[1], b) for b in multi)
    both = run(multi_positive_recovery=True)
    assert both == (expect_all, expect_all), f"--multi-positive-recovery must feed both: {both}"
    assert run(multi_positive_recovery=True, multi_positive_heads=True) == both
    print(f"multi-positive split ok (credit {len(expect)}, heads {len(expect_all)}, "
          f"multi-positive rows {sorted(multi)})")


def test_sampled_action_pairwise_credit():
    """Credit follows the recorded sampled drop, even when it differs from greedy argmin."""
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from parallel_train import counterfactual_credit

    C = 4
    mem = Membership(torch.zeros(1, 1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool),
                     torch.tensor([[[0, 1, 2]]]), torch.tensor([[[0, 2]]]), torch.tensor([[1]]))
    scores = torch.tensor([[[-2.0, 2.0, 0.0]]], requires_grad=True)  # greedy drops 0; sample dropped C*=1
    d = torch.softmax(-scores, -1)
    ids = mem.cands.permute(1, 0, 2) * C
    events = {}
    args = argparse.Namespace(credit_step="evict", credit_advantage="relative", ste_temp=1.0)
    loss = counterfactual_credit(d, ids, scores, mem, [(0, C, 1.0)], torch.tensor([2.0]),
                                 C, args, events)
    torch.testing.assert_close(loss, F.softplus(torch.tensor(-4.0)))
    assert events["credit_diag"]["realized"] == 1, "recorded sampled eviction must receive credit"
    loss.backward()
    assert scores.grad[0, 0, 1] < 0 < scores.grad[0, 0, 0], \
        "descent must raise C*'s keep score and lower the replacement victim's"
    saturated = torch.tensor([[[2.0, -10.0, 0.0]]], requires_grad=True)
    args.credit_step = "rerun"
    survival = counterfactual_credit(torch.softmax(-saturated, -1), ids, saturated, mem,
                                     [(0, C, 1.0)], torch.tensor([2.0]), C, args)
    survival.backward()
    assert torch.isfinite(survival) and saturated.grad[0, 0, 1] < -0.9, \
        "saturated wrong decisions must retain a strong corrective gradient"
    args.credit_advantage = "uniform"
    scores2 = torch.tensor([[[1.0, 2.0, 3.0]]], requires_grad=True)
    d2 = torch.softmax(-scores2, -1)
    both = [(0, C, 1.0), (0, 2 * C, 1.2)]
    multi = counterfactual_credit(d2, ids, scores2, mem, both, torch.tensor([2.0]), C, args)
    singles = [counterfactual_credit(d2, ids, scores2, mem, [a], torch.tensor([2.0]), C, args)
               for a in both]
    torch.testing.assert_close(multi, sum(singles) / 2,
                               msg="multi-positive credit must average, not multiply, row weight")
    print("sampled-action pairwise credit ok (recorded action != greedy action)")


def test_scorer_gradient_diagnostics():
    """Loss-specific gradient norms/cosine are exact and leave `.grad` untouched."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import scorer_gradient_diagnostics

    p = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
    stats = scorer_gradient_diagnostics(p.sum(), p[0] - p[1], [p])
    torch.testing.assert_close(stats["grad/scorer_base"], torch.sqrt(torch.tensor(2.0)))
    torch.testing.assert_close(stats["grad/scorer_recovery"], torch.sqrt(torch.tensor(2.0)))
    torch.testing.assert_close(stats["grad/scorer_recovery_over_base"], torch.tensor(1.0))
    torch.testing.assert_close(stats["grad/scorer_base_recovery_cos"], torch.tensor(0.0))
    assert p.grad is None
    (p.sum() + p[0] - p[1]).backward()
    assert p.grad is not None, "diagnostic autograd calls must preserve the training graph"
    print("scorer loss-specific gradient diagnostics ok")


def test_shared_transformer_components():
    """SSA and the baseline transformer must share/agree on their transformer pieces:
    SwiGLU/RMSNorm are literally the same classes; the two RoPE implementations are equal."""
    from needle_task import ssa, transformer
    from needle_task.transformer import RotaryEmbedding
    from needle_task.ssa import rope_tables
    assert ssa.SwiGLU is transformer.SwiGLU and ssa.RMSNorm is transformer.RMSNorm
    rot = RotaryEmbedding(32, 10_000.0)
    cos_t, sin_t = rot(16, torch.device("cpu"), torch.float64)
    cos_s, sin_s = rope_tables(torch.arange(16), 32, 10_000.0, torch.float64)
    torch.testing.assert_close(cos_t.squeeze(0).squeeze(0), cos_s, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(sin_t.squeeze(0).squeeze(0), sin_s, atol=1e-12, rtol=1e-12)
    print("shared transformer components ok (SwiGLU/RMSNorm identical classes, RoPE tables equal at 1e-12)")


def test_frozen_membership():
    """decide_frozen replay == brute-force prefix-top-M, slot order = admission order."""
    from needle_task.ssa_parallel import decide_frozen
    torch.manual_seed(0)
    _, cfg = tiny()
    B, T = 3, 14
    scores = torch.randn(B, T)
    mem = replay(B, T, cfg, scores.device, decide_frozen(scores))
    M, w = cfg.mem_chunks, cfg.window_chunks
    for b in range(B):
        for k in range(T):
            exited = list(range(max(0, k - w)))                       # chunks out of the window at step k
            expect = sorted(sorted(exited, key=lambda j: -scores[b, j].item())[:M])
            got = sorted(mem.residents[b, k][mem.valid[k]].tolist())
            assert got == expect, f"prefix-top-M mismatch at b={b} k={k}: {got} vs {expect}"
            res = mem.residents[b, k][mem.valid[k]].tolist()
            assert res == sorted(res), "slot order must be admission order (ascending chunk id)"
    print(f"frozen membership == prefix-top-M ok (B={B}, T={T}, E={mem.E})")


def test_frozen_ste_and_grads():
    """frozen_ste_w forward values are exactly 1; gradients reach the LocalScorer (tokens)
    and the backbone (prefill)."""
    from needle_task.ssa_parallel import LocalScorer, decide_frozen, frozen_features, frozen_ste_w
    torch.manual_seed(0)
    model, cfg = tiny()
    scorer = LocalScorer(cfg, radius=1)
    B, L = 2, 48
    ids = torch.randint(1, cfg.vocab_size, (B, L))
    for source in ("tokens", "prefill"):
        model.zero_grad(); scorer.zero_grad()
        feats = frozen_features(model, ids, source)
        scores = scorer(feats)
        T = feats.size(1)
        mem = replay(B, T, cfg, ids.device, decide_frozen(scores.detach()))
        w = frozen_ste_w(scores, mem, cfg)
        assert torch.all(w == 1.0), "frozen STE forward values must be exactly 1"
        logits = forward_parallel(model, ids, mem, ste_w=w)
        F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)).backward()
        assert scorer.head.weight.grad is not None and scorer.head.weight.grad.abs().sum() > 0, \
            f"no grad reached LocalScorer ({source})"
        if source == "prefill":
            g = model.blocks[0].attn.qkv.weight.grad
            assert g is not None and g.abs().sum() > 0, "prefill grads must reach the backbone"
    print("frozen STE forward==1 + gradient paths ok (tokens, prefill)")


def test_prefill_invariance():
    """The empty-membership prefill must be independent of whatever ids sit in the masked slots."""
    from needle_task.ssa_parallel import empty_membership
    torch.manual_seed(0)
    model, cfg = tiny()
    B, L = 2, 48
    ids = torch.randint(1, cfg.vocab_size, (B, L))
    T = L // cfg.chunk_size
    m1 = empty_membership(B, T, cfg, ids.device)
    m2 = empty_membership(B, T, cfg, ids.device)
    m2.residents = torch.randint(0, T, m2.residents.shape)            # garbage ids behind an all-False valid
    _, h1 = forward_parallel(model, ids, m1, return_h=True, need_logits=False)
    _, h2 = forward_parallel(model, ids, m2, return_h=True, need_logits=False)
    torch.testing.assert_close(h1, h2)
    print("prefill invariance ok (masked slots carry no influence)")


def test_token_scorer():
    """TokenScorer (resident-aware head on raw token embeddings): the head-only sweep yields a
    valid membership, gradients reach the head and the token embeddings, and the path optimizes."""
    import itertools
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import token_step
    from needle_task.ssa_parallel import TokenScorer

    torch.manual_seed(0)
    model, cfg = tiny()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    # 2026-08-03 init fix: pos/seg at the 0.02 model scale. nn.Embedding's N(0,1) default left
    # them ~86x above the content features — the scorer started position-dominated, and the
    # store's chunk summaries collapsed to one shared vector (pairwise cosine 1.0000), capping
    # the retrieval head at chance. The ratio below is shared-constant vs per-chunk signal.
    for w in (scorer.pos.weight, scorer.seg.weight):
        assert float(w.std()) < 0.05, "scorer embeddings must sit at the 0.02 model scale"
    from needle_task.ssa_parallel import frozen_features
    with torch.no_grad():
        s = scorer.chunk_cls(frozen_features(model, torch.randint(1, cfg.vocab_size, (2, 48)),
                                             "tokens")).flatten(0, 1)
    ratio = float(s.mean(0).norm() / (s - s.mean(0)).norm(dim=-1).mean())
    assert ratio < 20, f"store summaries collapsed toward a shared constant (ratio {ratio:.0f}x)"
    B, L = 2, 48
    pat = (torch.arange(L) % (cfg.vocab_size - 2) + 1)
    ids = pat[None].expand(B, L).contiguous()
    logits, mem, sel_d, sel_ids = token_step(model, scorer, ids)
    assert mem.E > 0 and sel_d.shape == (mem.E, B, cfg.mem_chunks + 1)
    F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)).backward()
    assert scorer.head.weight.grad is not None and scorer.head.weight.grad.abs().sum() > 0
    assert model.tok.weight.grad is not None, "token-embedding path must carry grad"
    opt = torch.optim.Adam(itertools.chain(model.parameters(), scorer.parameters()), lr=3e-3)
    losses = []
    for _ in range(200):
        logits, mem, _, _ = token_step(model, scorer, ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0], f"token path did not overfit: {losses[-1]:.3f}"
    print(f"token scorer ok (E={mem.E}, grads reach head+embeddings, overfit {losses[0]:.3f} -> {losses[-1]:.3f})")


def test_checkpointed_scorer_and_embedding_reuse():
    """E-sliced checkpointing must preserve scorer values/grads with E > slice size, and
    token_step's shared embedding storage must preserve the old two-lookup forward and grads."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import token_step
    from needle_task.ssa_parallel import TokenScorer, frozen_features, ste_weights
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=3, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    with torch.no_grad():
        f = frozen_features(model, ids, "tokens")
        mem = sweep_decisions(scorer, f, f.size(1), cfg)
    params = dict(model=model.tok.weight, **dict(scorer.named_parameters()))

    def score_run(sliced):
        f = frozen_features(model, ids, "tokens")
        sc = (checkpointed_batched_scorer(scorer, f, mem, cfg, max_batch_steps=3)
              if sliced else batched_scorer(scorer, f, mem, cfg))
        grads = torch.autograd.grad(sc.square().mean(), tuple(params.values()))
        return sc, dict(zip(params, grads))

    full, gf = score_run(False); sliced, gs = score_run(True)
    assert mem.E > 1, "test must exercise multiple E slices"
    torch.testing.assert_close(sliced, full, atol=1e-6, rtol=1e-5)
    for n in gf:
        torch.testing.assert_close(gs[n], gf[n], atol=1e-6, rtol=1e-5, msg=lambda m: f"sliced scorer {n}: {m}")

    def reference():
        f = frozen_features(model, ids, "tokens")
        with torch.no_grad():
            m = sweep_decisions(scorer, f, f.size(1), cfg)
        sc = batched_scorer(scorer, f, m, cfg)
        d = torch.softmax(-sc / cfg.ste_temp, -1)
        lg = forward_parallel(model, ids, m, ste_w=ste_weights(d, m, cfg, f.size(1)))
        return lg, d.permute(1, 0, 2)

    all_params = {f"model.{n}": p for n, p in model.named_parameters()} | \
                 {f"scorer.{n}": p for n, p in scorer.named_parameters()}
    lg0, d0 = reference()
    F.cross_entropy(lg0[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)).backward()
    g0 = {n: p.grad.clone() for n, p in all_params.items() if p.grad is not None}
    model.zero_grad(); scorer.zero_grad()
    lg1, _, d1, _ = token_step(model, scorer, ids)
    F.cross_entropy(lg1[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)).backward()
    assert torch.equal(lg1, lg0) and torch.equal(d1, d0), "embedding reuse changed forward values"
    for n, g in g0.items():
        torch.testing.assert_close(all_params[n].grad, g, atol=1e-6, rtol=1e-5,
                                   msg=lambda m: f"embedding reuse {n}: {m}")
    print(f"checkpointed scorer slices + embedding reuse ok (E={mem.E}, slice=1)")


def test_token_step_backbone_nograd():
    """The flush's measurement forward (backbone_grad=False) must return value-identical
    logits/membership/policy with NO autograd graph on the backbone outputs, while the scorer
    replay keeps its credit grad path into the head and the token embeddings."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import token_step
    from needle_task.ssa_parallel import TokenScorer
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=3, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    lg1, m1, d1, i1, s1 = token_step(model, scorer, ids, return_scores=True)
    lg0, m0, d0, i0, s0 = token_step(model, scorer, ids, return_scores=True, backbone_grad=False)
    assert m1.E > 0 and torch.equal(m0.decisions, m1.decisions)
    torch.testing.assert_close(lg0, lg1, atol=1e-5, rtol=1e-5)   # ste_w forward == 1: same values
    assert torch.equal(d0, d1) and torch.equal(i0, i1)
    assert not lg0.requires_grad and lg1.requires_grad, "measurement forward must carry no graph"
    assert d0.requires_grad and s0.requires_grad, "credit path (scores) must keep grad"
    g = torch.autograd.grad(s0.square().mean(), (scorer.head.weight, model.tok.weight))
    assert all(x.abs().sum() > 0 for x in g), "scorer credit must reach head + embeddings"
    print(f"token_step backbone_grad=False ok (E={m1.E}, values equal, graph-free logits)")


def test_token_step_no_read_ste():
    """--no-read-ste ablation contract: identical forward VALUES (STE forward weight == 1),
    but the scorer's LM-path gradient is severed — an LM loss reaches model.tok yet leaves the
    scorer untouched — while the credit path (scores) still carries grad to the scorer."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import token_step
    from needle_task.ssa_parallel import TokenScorer
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=3, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    lg1, m1, d1, i1, s1 = token_step(model, scorer, ids, return_scores=True)
    lg0, m0, d0, i0, s0 = token_step(model, scorer, ids, return_scores=True, read_ste=False)
    assert m1.E > 0 and torch.equal(m0.decisions, m1.decisions)
    torch.testing.assert_close(lg0, lg1, atol=1e-5, rtol=1e-5)     # value-identical forward
    lm = F.cross_entropy(lg0[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
    g = torch.autograd.grad(lm, (model.tok.weight, scorer.head.weight), allow_unused=True,
                            retain_graph=True)
    assert g[0] is not None and g[0].abs().sum() > 0, "backbone path must stay live"
    assert g[1] is None or g[1].abs().sum() == 0, "LM loss must NOT reach the scorer without the read STE"
    gs = torch.autograd.grad(s0.square().mean(), scorer.head.weight)
    assert gs[0].abs().sum() > 0, "credit path (scores) must still carry scorer grad"
    print(f"token_step read_ste=False ok (E={m1.E}, values equal, scorer LM-path severed, credit live)")


def test_distill_checkpoint_and_lm_short_circuit():
    """Checkpointing the twin/student/scorer preserves distillation, while LM's provably
    all-zero retained-chunk mass returns without the otherwise dead teacher analysis pass."""
    import argparse
    import copy
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from parallel_train import answer_attention_mass, distill_step
    from needle_task.model import build_model
    from needle_task.ssa_parallel import TokenScorer, frozen_features

    class NeverCalled(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.blocks = torch.nn.ModuleList(); self.calls = 0
        def forward(self, ids):
            self.calls += 1
            raise AssertionError("zero-mass LM path ran the teacher analysis")

    ids = torch.arange(24).remainder(15).add(1).view(2, 12)
    lm_mask = torch.zeros_like(ids, dtype=torch.bool); lm_mask[:, 1:] = True
    bomb = NeverCalled()
    assert not answer_attention_mass(bomb, ids, lm_mask, 4).any() and bomb.calls == 0

    torch.manual_seed(1)
    base, cfg, ids = make("original", B=256, L=64)
    base.scorer = torch.nn.Identity()
    head = TokenScorer(cfg, dim=32, layers=1)
    twin = build_model(vocab_size=cfg.vocab_size, pad_id=0, max_seq_len=64, n_layers=2,
                       d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -8:] = True
    E = ids.size(1) // cfg.chunk_size - cfg.window_chunks - cfg.mem_chunks
    assert E > 2048 // ids.size(0), "distill test must cross the production E-slice boundary"

    def run(checkpoint):
        model, scorer, teacher = copy.deepcopy(base), copy.deepcopy(head), copy.deepcopy(twin)
        opt = torch.optim.AdamW(teacher.parameters(), lr=1e-3)
        args = argparse.Namespace(grad_checkpoint=checkpoint, distill_temp=1.0, distill_weight=1.0)
        feats = frozen_features(model, ids, "tokens")
        loss, logits, twin_loss = distill_step(model, teacher, opt, ids, amask, cfg.chunk_size,
                                               args, scorer=scorer, feats=feats)
        loss.backward()
        grads = {f"model.{n}": p.grad for n, p in model.named_parameters()} | \
                {f"scorer.{n}": p.grad for n, p in scorer.named_parameters()}
        return loss.detach(), logits.detach(), twin_loss, grads, teacher.state_dict()

    plain, checked = run(False), run(True)
    torch.testing.assert_close(checked[0], plain[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(checked[1], plain[1], atol=1e-6, rtol=1e-5)
    assert abs(checked[2] - plain[2]) < 1e-6
    for n, g in plain[3].items():
        assert (g is None) == (checked[3][n] is None)
        if g is not None:
            torch.testing.assert_close(checked[3][n], g, atol=1e-5, rtol=1e-4,
                                       msg=lambda m: f"distill grad {n}: {m}")
    for n, p in plain[4].items():
        torch.testing.assert_close(checked[4][n], p, atol=1e-6, rtol=1e-5,
                                   msg=lambda m: f"twin update {n}: {m}")
    print(f"distill checkpoint equivalence + zero-mass LM short-circuit ok (E={E}, step=8)")


def test_no_teacher_distill_cli():
    """The explicit opt-out must override a manifest's nonzero --distill-frac."""
    from unittest.mock import patch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from parallel_train import parse_args as hidden_args
    from token_train import parse_args as token_args
    for parse in (hidden_args, token_args):
        with patch.object(sys, "argv", ["train", "--distill-frac", "0.5", "--no-teacher-distill"]):
            args = parse()
        assert args.no_teacher_distill and args.distill_frac == 0.0
        with patch.object(sys, "argv", ["train", "--distill-frac", "0.5"]):
            assert parse().distill_frac == 0.5
    print("explicit teacher-distillation opt-out ok")


def test_lmvt_recovery_and_train_pacing():
    """Language pacing is fixed; task pacing uses patient train-only chunk retention."""
    from argparse import Namespace
    from unittest.mock import patch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import needle_chunk_retention, parse_args, recovery_active
    from needle_task.train import Curriculum
    with patch.object(sys, "argv", ["train", "--task", "lm_vt", "--recovery-language",
                                    "--train-retention-gate", "--stage-gate-patience", "2",
                                    "--stage-probe-examples", "128", "--language-stage-epochs", "5"]):
        parsed = parse_args()
    assert (parsed.recovery_language and parsed.train_retention_gate
            and parsed.stage_gate_patience == 2 and parsed.stage_probe_examples == 128
            and parsed.language_stage_epochs == 5)
    cur = Curriculum([{"task": "lm_text", "context_length": 32},
                      {"task": "lm_vt", "context_length": 32, "num_pairs": 2},
                      {"task": "lm_vt", "context_length": 32, "num_pairs": 4},
                      {"task": "lm_vt", "context_length": 32, "num_pairs": 6}], 0.8, 10)
    args = Namespace(task="lm_vt", curriculum=True, recovery_warmup=10,
                     recovery_language=False)
    assert not recovery_active(args, 1, cur, False, False)
    args.recovery_language = True
    assert recovery_active(args, 1, cur, False, False)
    assert not recovery_active(args, 1, cur, True, False)
    for _ in range(4):
        assert cur.advance_if(float("-inf"), 5) == (False, False)
    assert cur.advance_if(float("-inf"), 5) == (True, True)
    assert cur.is_task_stage and recovery_active(args, 6, cur, False, False)
    for metric in (0.81, 0.79, 0.81):
        assert cur.advance_if(metric, 10, 2) == (False, False)
    assert cur.advance_if(0.82, 10, 2) == (True, False)
    for _ in range(9):
        assert cur.advance_if(0.0, 10, 2) == (False, False)
    assert cur.advance_if(0.0, 10, 2) == (True, True) and cur.final

    from needle_task.ssa_parallel import Membership
    residents = torch.full((2, 6, 2), -1, dtype=torch.long)
    residents[0, 5] = torch.tensor([0, 1]); residents[1, 5] = torch.tensor([0, 3])
    mem = Membership(residents, torch.ones(6, 2, dtype=torch.bool),
                     torch.empty(2, 0, 3, dtype=torch.long), torch.empty(2, 0, 2, dtype=torch.long),
                     torch.empty(2, 0, dtype=torch.long))
    items = [{"answer_start": 24, "needle_spans": ((0, 3), (4, 3))} for _ in range(2)]
    probe = needle_chunk_retention(items, mem, 4, 1)
    assert probe == {"chunk_recall": 0.75, "all_available": 0.5, "required_chunks": 4}
    print("lmvt language recovery + train-retention pacing ok")


def test_token_scorer_positions_and_cls_exactness():
    """Raw-token heads need within-chunk order; final-block CLS-only evaluation stays exact."""
    from needle_task.ssa_parallel import TokenScorer
    torch.manual_seed(0)
    _, cfg = tiny()
    scorer = TokenScorer(cfg, dim=32, layers=2).eval()
    res = torch.randn(2, cfg.mem_chunks, cfg.chunk_size, cfg.d_model)
    cand = torch.randn(2, 1, cfg.chunk_size, cfg.d_model)
    win = torch.randn(2, cfg.window_chunks, cfg.chunk_size, cfg.d_model)

    def full_reference():
        B, _, C, _ = res.shape
        x = scorer.inp(torch.cat([res, cand], 1)) + scorer.pos.weight[None, None]
        ns = x.size(1); ids = torch.arange(ns)
        toks = [(x + scorer.seg(ids)[None, :, None]).reshape(B, ns * C, -1)]
        wseg = scorer.seg(torch.full((win.size(1),), scorer.M + 1, dtype=torch.long))
        toks.append((scorer.inp(win) + scorer.pos.weight[None, None] +
                     wseg[None, :, None]).reshape(B, -1, x.size(-1)))
        y = torch.cat([(scorer.cls + scorer.seg(ids))[None].expand(B, ns, -1)] + toks, 1)
        for blk in scorer.blocks:
            y = y + blk["attn"](blk["n1"](y)); y = y + blk["ffn"](blk["n2"](y))
        return scorer.head(y[:, :ns]).squeeze(-1)

    torch.testing.assert_close(scorer(res, cand, win), full_reference(), atol=1e-6, rtol=1e-6)
    swapped = res.clone(); swapped[:, 0] = swapped[:, 0, [1, 0, 2, 3]]
    assert (scorer(res, cand, win) - scorer(swapped, cand, win)).abs().max() > 1e-6
    assert not hasattr(SSAModel(cfg).scorer, "pos"), "hidden states already encode order; no second position table"
    print("token position embeddings + exact final-block CLS-only evaluation ok")


def test_flex_single_copy():
    """Flex values on every host; captured slot-embedding gradients additionally on CUDA.
    Needs its own config: the flex Triton kernel requires head_dim >= 16, and tiny()'s
    d32/h4 gives 8 (the compiled kernel refuses with NYI: E=8 — real models run 32-64)."""
    torch.manual_seed(0)
    cfg = SSAConfig(vocab_size=16, pad_id=0, max_seq_len=64, n_layers=2, d_model=64,
                    n_heads=4, d_ff=128, dropout=0.0, chunk_size=4, mem_chunks=4,
                    window_chunks=2, position_mode="original")
    model = SSAModel(cfg)
    ids = torch.randint(1, cfg.vocab_size, (2, 48))
    if torch.cuda.is_available():
        model, ids = model.cuda(), ids.cuda()
    else:
        import importlib
        importlib.import_module("torch.nn.attention.flex_attention")._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = True
    mem = replay(ids.size(0), n_chunks(ids.size(1), cfg.chunk_size), cfg, ids.device,
                 decide_recency(cfg.chunk_size))
    with torch.no_grad():
        ref = forward_parallel(model, ids, mem, use_flex=False)
        got = forward_parallel(model, ids, mem, use_flex=True)
    torch.testing.assert_close(got, ref, atol=3e-4, rtol=3e-4)
    if not torch.cuda.is_available():
        print("flex single-copy forward values ok; backward skipped (CUDA unavailable)"); return
    loss = lambda x: x.float().square().mean()
    ref = forward_parallel(model, ids, mem, use_flex=False); loss(ref).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    got = forward_parallel(model, ids, mem, use_flex=True); loss(got).backward()
    torch.testing.assert_close(got, ref, atol=3e-4, rtol=3e-4)
    for n, p in model.named_parameters():
        if n in grads:
            torch.testing.assert_close(p.grad, grads[n], atol=2e-3, rtol=2e-3,
                                       msg=lambda m: f"flex grad mismatch at {n}: {m}")
    assert model.seg.grad is not None and model.seg.grad.abs().sum() > 0
    # multi-block at real head_dim: per-arch Triton shared-memory limits only bite once the
    # sequence spans several 128-token blocks (RTX Blackwell ~99KB/SM OOM'd exactly there)
    cfg2 = SSAConfig(vocab_size=16, pad_id=0, max_seq_len=512, n_layers=2, d_model=256,
                     n_heads=4, d_ff=512, dropout=0.0, chunk_size=8, mem_chunks=4,
                     window_chunks=1, position_mode="original")
    m2 = SSAModel(cfg2).cuda()
    ids2 = torch.randint(1, cfg2.vocab_size, (2, 384), device="cuda")
    mem2 = replay(2, n_chunks(384, 8), cfg2, ids2.device, decide_recency(8))
    got2 = forward_parallel(m2, ids2, mem2, use_flex=True)
    loss(got2).backward()
    torch.testing.assert_close(got2, forward_parallel(m2, ids2, mem2, use_flex=False),
                               atol=3e-4, rtol=3e-4)
    # shape-diversity guarantee: recovery tiles and decode sweep near-arbitrary (B, L); under
    # dynamic=True these must NOT recompile per shape (per-shape specialization overflowed the
    # 64-graph cache 40 epochs into wave 2 — "last reason: B == 45"). A tiny recompile budget
    # turns any residual specialization into a preflight failure on the target card.
    import torch._dynamo as dynamo
    dynamo.reset()               # the budget-8 clamp assumed a cold cache; test_flex_ste_fused
                                 # running earlier in the same preflight process fills
                                 # flex_attention cache entries, so the sweep's own B=1 -> B=2
                                 # dynamic-generalization recompile blew the limit
                                 # (FailOnRecompileLimitHit at equivalence preflight, 2026-07-27).
                                 # Reset makes the assertion order-independent; config values
                                 # are untouched by reset().
    old_limit = dynamo.config.cache_size_limit
    dynamo.config.cache_size_limit = 8
    try:
        with torch.no_grad():
            for b in range(1, 11):
                idsb = torch.randint(1, cfg2.vocab_size, (b, 128 + 16 * b), device="cuda")
                memb = replay(b, n_chunks(idsb.size(1), 8), cfg2, idsb.device, decide_recency(8))
                forward_parallel(m2, idsb, memb, use_flex=True)
    finally:
        dynamo.config.cache_size_limit = old_limit
    print("flex single-copy values + captured-buffer grads + multi-block + 10-shape sweep ok")


def test_flex_ste_fused():
    """Fused STE (two-call logsumexp identity) == gather post-softmax multiply — as FUNCTIONS
    of the read weights, not only at the STE forward point w == 1: softmax(s+u)V * exp(lse_u -
    lse_0) == sum_k P_k e^{u_k} v_k identically, so outputs AND every gradient (backbone, seg,
    and d ste_w = P(g.v), uncentered) must match at random positive weights too. CPU checks
    forward values (flex has no CPU backward); CUDA checks the full gradient set."""
    torch.manual_seed(0)
    cfg = SSAConfig(vocab_size=16, pad_id=0, max_seq_len=64, n_layers=2, d_model=64,
                    n_heads=4, d_ff=128, dropout=0.0, chunk_size=4, mem_chunks=4,
                    window_chunks=2, position_mode="original")
    model = SSAModel(cfg)
    ids = torch.randint(1, cfg.vocab_size, (2, 48))
    cuda = torch.cuda.is_available()
    if cuda:
        model, ids = model.cuda(), ids.cuda()
    else:
        import importlib
        importlib.import_module("torch.nn.attention.flex_attention")._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = True
    B, T = ids.size(0), n_chunks(ids.size(1), cfg.chunk_size)
    mem = replay(B, T, cfg, ids.device, decide_recency(cfg.chunk_size))

    def weights(kind):                            # leaf -> w: "ste" is the production form
        raw = torch.zeros(B, T, cfg.mem_chunks, device=ids.device, requires_grad=True)
        if kind == "ste":
            return raw, raw + (1 - raw).detach()               # forward 1; dw/draw = 1
        return raw, torch.exp(raw + 0.3 * torch.randn_like(raw.detach()))

    for kind in ("ste", "rand"):
        for cen in (False, True):                 # exact (2-call) and centered/advantage (1-call)
            torch.manual_seed(2)
            _, w = weights(kind)
            with torch.no_grad():
                ref = forward_parallel(model, ids, mem, ste_w=w, ste_centered=cen, use_flex=False)
                got = forward_parallel(model, ids, mem, ste_w=w, ste_centered=cen, use_flex=True)
            torch.testing.assert_close(got, ref, atol=3e-4, rtol=3e-4)
    if not cuda:
        print("fused-STE forward values ok (exact + centered, ste + random weights); backward skipped (CUDA unavailable)")
        return

    params = [p for n, p in model.named_parameters() if not n.startswith("scorer.")]
    def run(use_flex, kind, cen):
        torch.manual_seed(2)                      # identical random shift on both paths
        raw, w = weights(kind)
        logits = forward_parallel(model, ids, mem, ste_w=w, ste_centered=cen, use_flex=use_flex)
        return logits, torch.autograd.grad(logits.float().square().mean(), (raw, *params))
    wgrads = {}
    for kind in ("ste", "rand"):
        for cen in (False, True):
            ref, gr = run(False, kind, cen)
            got, gg = run(True, kind, cen)
            torch.testing.assert_close(got, ref, atol=3e-4, rtol=3e-4)
            assert gg[0].abs().sum() > 0, "read-weight gradient did not flow through the fused path"
            for a, b in zip(gg, gr):
                torch.testing.assert_close(a, b, atol=2e-3, rtol=2e-3,
                                           msg=lambda m: f"fused-STE grad mismatch [{kind} cen={cen}]: {m}")
            wgrads[(kind, cen)] = gg[0]
    # the flag must actually switch semantics: exact vs centered weight grads differ...
    assert not torch.allclose(wgrads[("ste", False)], wgrads[("ste", True)], atol=1e-5), \
        "exact and centered STE produced identical weight gradients"
    # ...while backbone grads at the STE point (w == 1) are shared (both are plain attention fwd)
    print("fused-STE == gather for BOTH forms (exact 2-call + centered 1-call): values + full gradient sets ok")


def test_overfit_frozen():
    """Route B end-to-end: the frozen-score path optimizes to near-zero loss."""
    from needle_task.ssa_parallel import LocalScorer, decide_frozen, frozen_features, frozen_ste_w
    torch.manual_seed(0)
    model, cfg = tiny()
    scorer = LocalScorer(cfg, radius=1)
    B, L = 2, 48
    pat = (torch.arange(L) % (cfg.vocab_size - 2) + 1)
    ids = pat[None].expand(B, L).contiguous()
    import itertools
    opt = torch.optim.Adam(itertools.chain(model.parameters(), scorer.parameters()), lr=3e-3)
    losses = []
    for _ in range(200):
        feats = frozen_features(model, ids, "tokens")
        scores = scorer(feats)
        T = feats.size(1)
        mem = replay(B, T, cfg, ids.device, decide_frozen(scores.detach()))
        logits = forward_parallel(model, ids, mem, ste_w=frozen_ste_w(scores, mem, cfg))
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    print(f"frozen overfit loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < 0.3 * losses[0], f"did not overfit: {losses[-1]:.3f}"


def test_overfit_parallel():
    torch.manual_seed(0)
    model, cfg = tiny()
    B, L = 2, 48
    pat = (torch.arange(L) % (cfg.vocab_size - 2) + 1)
    ids = pat[None].expand(B, L).contiguous()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(200):
        mem, _ = solve_mask(model, ids, 2)
        logits, _, _ = training_pass(model, ids, mem)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    print(f"parallel overfit loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < 0.3 * losses[0], f"did not overfit: {losses[-1]:.3f}"


def test_graphed_sweep():
    """CUDA-graph replay of the mask sweep == eager sweep_decisions, across changed inputs
    and an in-place weight update (replay must read current weights by pointer, as Adam
    updates them). Also with score_ema on: the running EMA state is graph-pool tensors the
    recorded kernels rebuild each replay. Skips without CUDA — the cluster preflights run it
    on the target card."""
    if not torch.cuda.is_available():
        if __name__ != "__main__":
            import pytest
            pytest.skip("CUDA required for this test")
        print("graphed sweep skipped (CUDA unavailable)"); return
    import dataclasses
    from needle_task.ssa_parallel import SweepGraph, TokenScorer
    model, cfg, ids = make("original")
    scorer = TokenScorer(cfg, dim=32, layers=2).cuda()
    feats = torch.randn(3, 12, cfg.chunk_size, cfg.d_model, device="cuda")
    g = SweepGraph(scorer, feats, 12, cfg)
    for f in (feats, torch.randn_like(feats)):
        got, ref = g.run(f), sweep_decisions(scorer, f, 12, cfg)
        assert torch.equal(got.decisions, ref.decisions) and torch.equal(got.residents, ref.residents)
    with torch.no_grad():
        for p_ in scorer.parameters():
            p_.add_(torch.randn_like(p_) * 0.1)               # in-place, like an optimizer step
    f = torch.randn_like(feats)
    got, ref = g.run(f), sweep_decisions(scorer, f, 12, cfg)
    assert torch.equal(got.decisions, ref.decisions), "graph replay stale after in-place weight update"
    cfg_e = dataclasses.replace(cfg, score_ema=0.9)
    ge = SweepGraph(scorer, feats, 12, cfg_e)
    for f in (feats, torch.randn_like(feats)):
        got, ref = ge.run(f), sweep_decisions(scorer, f, 12, cfg_e)
        assert torch.equal(got.decisions, ref.decisions), "EMA graph replay != eager EMA sweep"
    print("graphed sweep == eager (inputs varied, in-place weight update, score_ema) ok")


def test_score_ema_equivalence(mode="original"):
    """score_ema: the sequential-with-EMA memory trajectory == both parallel decision channels'
    converged trajectory (gs runs the same running state inside sweep_decisions; jacobi
    reconstructs it with ema_smooth along the recorded lineage). The first decision is
    EMA-neutral by construction (state initializes at the raw scores), and smoothing must
    actually change the downstream trajectory vs beta=0 at these (seeded random) weights."""
    import dataclasses
    model, cfg, ids = make(mode, B=4, L=64)
    cfg_e = dataclasses.replace(cfg, score_ema=0.9)
    model_e = SSAModel(cfg_e)
    model_e.load_state_dict(model.state_dict())
    trace = model_e.mem_trace(ids)                            # sequential-with-EMA trajectory
    for sweep in ("jacobi", "gs"):
        mem, drifts = solve_mask(model_e, ids, "conv", sweep=sweep)
        starts = torch.where(mem.valid[None], mem.residents * cfg.chunk_size,
                             torch.full_like(mem.residents, -1))
        assert torch.equal(starts.permute(1, 0, 2), trace), f"[{sweep}] EMA trajectory != sequential"
        assert drifts[-1] == 0.0
    _, d0, _ = model(ids, return_select=True)
    _, dE, _ = model_e(ids, return_select=True)
    torch.testing.assert_close(d0[0], dE[0])                  # identical prefix: first decision EMA-neutral
    memE, _ = solve_mask(model_e, ids, "conv")
    mem0, _ = solve_mask(model, ids, "conv")
    assert (mem0.decisions != memE.decisions).any(), "score_ema=0.9 changed nothing at seeded weights"
    print(f"[{mode}] score_ema equivalence ok (sequential == gs == jacobi; trajectory differs from raw)")


def test_solver_flip_stats(mode="original"):
    """solve_mask's stats hook: per-sweep flip counts must equal the reported drift fractions,
    and the margin tensors must partition the decision sites (flip + stable = B*E per sweep)."""
    model, cfg, ids = make(mode)
    stats = {}
    mem, drifts = solve_mask(model, ids, "conv", stats=stats)
    assert len(stats["flips"]) == len(drifts)
    n_dec = mem.decisions.numel()
    for f, d, fm, sm in zip(stats["flips"], drifts, stats["flip_margins"], stats["stable_margins"]):
        assert f == round(d * n_dec)
        assert fm.numel() == f and fm.numel() + sm.numel() == n_dec
    assert stats["flips"][-1] == 0, "converged final sweep must report zero flips"
    print(f"[{mode}] solver flip stats ok ({len(drifts)} sweeps, flips={stats['flips']})")


def test_deferred_recovery():
    """stash/flush mechanics for --recovery-defer: the stash banks the per-step cap of worst
    triggered rows and counts all fired; the flush searches the buffer once, clears it, and
    anchored headless path searches every banked row even if the global trigger changes."""
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import stash_recovery, flush_recovery
    from needle_task.ssa_parallel import TokenScorer
    model, cfg, ids = make("original", B=4, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -6:-1] = True
    spans = [((0, 4),)] * ids.size(0)
    base_args = dict(recovery_trigger=-1.0, recovery_max=0, recovery_frac=0.5, recovery_accept=0.9,
                     search_rows=64, search_topk=0, search_first=0, search_spread=0, search_fallback=0,
                     credit_step="both", grad_checkpoint=False, placebo_rows=0, accept_horizon=0)
    args = argparse.Namespace(**base_args)
    per_ex = torch.tensor([3.0, 2.0, 1.0, 0.5])
    buf = []
    fired = stash_recovery(buf, ids, amask, spans, per_ex, args)
    assert fired == 4 and len(buf) == 1 and buf[0][0].size(0) == 2   # cap = frac 0.5 x B=4 -> worst 2
    assert torch.equal(buf[0][0], ids[:2]), "stash must keep the worst-loss rows"
    heal = argparse.Namespace(**{**base_args, "recovery_trigger": 1e9})
    L, L_corr, L_conf, n_conf, nr, red, ntrue, nbuf, alive, L_hd, hm = flush_recovery(
        model, scorer, buf, heal, cfg.chunk_size, ids.device, norm_n=8)
    assert buf == [] and nbuf == 2 and alive == 2 and nr == 0, "anchored recovery searches banked rows using position-local losses"
    assert hm["searched"] > 0 and float(L_hd) == 0.0 and float(L_corr) == 0.0 and float(L_conf) == 0.0
    stash_recovery(buf, ids, amask, spans, per_ex, args)
    L, L_corr, L_conf, n_conf, nr, red, ntrue, nbuf, alive, L_hd, hm = flush_recovery(
        model, scorer, buf, args, cfg.chunk_size, ids.device, norm_n=8)
    assert buf == [] and nbuf == 2 and alive == 2, "trigger=-1 rows must re-verify as failing"
    assert L.dim() == 0 and float(L_corr) == 0.0 and n_conf == 0   # corrected/confirm are v3-only
    print(f"deferred recovery stash/flush ok (banked-row anchoring + re-verified search, nr={nr})")


def test_flush_no_evictions():
    """REGRESSION (bbmatch pilot, 2026-07-23): a flush whose buffered rows are too short to
    evict anything (T <= M + w, so E == 0 and sel_d is empty) must still return head metrics
    with the FULL credit_diag contract — the trainer reads hm["occurrences"]/["realized"]
    directly. Without the twin warmup, recovery runs from epoch 1, and short early-curriculum
    stages (alias M=16 needs ~144 tokens before E > 0) hit this on their very first flush:
    recovery_credit's E==0 early return used to skip the events bookkeeping -> KeyError."""
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import flush_recovery
    from needle_task.retrieval import RetrievalHeads
    from needle_task.ssa_parallel import TokenScorer
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=4, L=20)              # T=5 <= M+w=6 -> E == 0
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    rheads = RetrievalHeads(cfg.d_model, cfg.d_model, d_r=16)  # summary_source "mean" -> d_sum = d_model
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -4:-1] = True
    args = argparse.Namespace(recovery_trigger=-1.0, recovery_max=0, recovery_frac=0.5,
                              recovery_accept=0.9, search_rows=64, search_topk=0, search_first=0,
                              search_spread=0, search_fallback=0, credit_step="both",
                              grad_checkpoint=False, placebo_rows=0, retrieve_propose=0,
                              summary_source="mean")
    buf = [(ids[:2], amask[:2], [((0, 4),)] * 2)]
    L, L_corr, L_conf, n_conf, nr, red, ntrue, nbuf, alive, L_hd, hm = flush_recovery(
        model, scorer, buf, args, cfg.chunk_size, ids.device, norm_n=4, rheads=rheads)
    assert nr == 0 and float(L) == 0.0 and hm is not None
    for k in ("occurrences", "realized", "pdrop_sum", "rank_sum", "margin_sum",
              "pairwise_sum", "victim_pdrop_sum", "advantage_sum"):
        assert hm[k] == 0, f"credit_diag key {k} missing/nonzero on the E==0 flush"
    assert hm["accepted_sweep"] == 0 and hm["plan_candidates"] == 0
    print("E==0 flush ok (empty credit_diag contract emitted; no KeyError)")


def test_head_nominate():
    """Position-anchored, head-nominated recovery: per-position reps are finite and the right
    shape, nomination anchors land on predicting positions, the acceptance window is the
    anchor's read horizon (strictly after the anchor, in target space), and the anchored
    candidate plan only offers chunks evicted BEFORE the anchor's window — never residents."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from needle_task.retrieval import RetrievalHeads, anchor_window, nominate, position_reps
    from needle_task.ssa_parallel import frozen_features
    from parallel_train import _candidate_plan_at
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=3, L=48)
    heads = RetrievalHeads(cfg.d_model, cfg.d_model, d_r=16)
    mem, _ = solve_mask(model, ids, "conv")
    _, h = forward_parallel(model, ids, mem, return_h=True)
    store = heads.summaries(frozen_features(model, ids, "tokens").mean(2))
    z = position_reps(heads, store, h, mem)
    assert z.shape == (3, 48, cfg.d_model + 16) and z.isfinite().all()
    pm = torch.zeros(3, 48, dtype=torch.bool); pm[:, 8:-1] = True
    best, anchors = nominate(heads, z, pm)
    assert best.isfinite().all() and pm[torch.arange(3), anchors].all()
    wm = anchor_window(anchors, 48, cfg.chunk_size)
    assert (wm.sum(1) <= cfg.chunk_size).all()
    assert not wm[torch.arange(3), anchors].any(), "window must start AFTER the anchor"
    assert wm[torch.arange(3), (anchors + 1).clamp(max=47)].all(), "failed token must be first element"
    assert anchor_window(anchors, 48, 1).sum(1).max() == 1     # --accept-horizon 1 = single token
    plan = _candidate_plan_at(anchors, list(range(3)), mem, cfg.chunk_size, cfg.window_chunks)
    for b, starts in plan:
        kp = min(int(anchors[b]) // cfg.chunk_size, mem.residents.size(1) - 1)
        assert (starts < (kp - cfg.window_chunks) * cfg.chunk_size).all()
        res = mem.residents[b, kp][mem.valid[kp]].cpu() * cfg.chunk_size
        assert not torch.isin(starts, res).any(), "anchored plan offered a resident chunk"
    print("head-nominate mechanics ok (reps, anchors, window, anchored plan)")


def test_retrieval_heads():
    """Recovery v2 mechanics: search events train the heads (InfoNCE targets the accepted C*
    among that event's searched candidates; trigger BCE labels by acceptance), propose_plan
    orders candidates by head score and truncates to k, and head gradients never touch the
    model (inputs detached)."""
    import argparse
    from needle_task.retrieval import RetrievalHeads, propose_plan, rank_auc, retrieval_losses, summary_vectors
    from needle_task.ssa_parallel import TokenScorer
    torch.manual_seed(0)
    B, T, C, d = 4, 12, 4, 32
    _, cfg0, _ = make("original")
    tsc = TokenScorer(cfg0, dim=16, layers=2)
    cfeats = torch.randn(B, T, C, cfg0.d_model)
    cls = summary_vectors("cls", tsc, cfeats, None)            # the default store source
    assert cls.shape == (B, T, 16) and not cls.requires_grad
    solo = tsc.chunk_cls(cfeats[:, 3:4])[:, 0]                 # write-once semantics:
    assert torch.allclose(cls[:, 3], solo, atol=1e-5), "chunk summary must not depend on other chunks"
    heads = RetrievalHeads(d, d, d_r=16)
    feats = torch.randn(B, T, C, d)
    h = torch.randn(B, T, C, d, requires_grad=True)
    amask = torch.zeros(B, T * C, dtype=torch.bool); amask[:, -6:] = True
    tl = torch.rand(B, T * C)
    store, hrep = heads.summaries(feats.mean(2)), heads.rep(h, amask, tl, k=4)
    rep_all = heads.rep(h, amask)                              # no-loss fallback: plain masked mean
    assert hrep.shape == rep_all.shape == (B, d) and not torch.allclose(hrep, rep_all)
    residents = torch.tensor([[3, 5], [3, 5], [3, 5], [3, 5]])
    rep = heads.condition(store, residents, torch.ones(2, dtype=torch.bool), hrep)
    assert rep.shape == (B, d + 16)                            # [hidden ; resident readout]
    empty = heads.condition(store, residents, torch.zeros(2, dtype=torch.bool), hrep)
    assert torch.equal(empty[:, d:], torch.zeros(B, 16)) and empty.isfinite().all()
    events = {"plan": [(0, torch.tensor([0, 4, 8])), (1, torch.tensor([4, 8])), (2, torch.tensor([0, 8]))],
              "accepted": [(0, 8, 0.1), (0, 4, 0.2), (2, 0, 0.2)]}
    L_nce, L_trig, m = retrieval_losses(heads, store, rep, events, C, B, feats.device,
                                        residents=residents)
    with torch.no_grad():
        sc = heads.scores(store, rep)
        expected = (torch.logsumexp(sc[0, :3], 0) - torch.logsumexp(sc[0, 1:3], 0)
                    + F.cross_entropy(sc[2, [0, 2]][None], torch.tensor([0]))) / 2
    torch.testing.assert_close(L_nce, expected)
    assert m["head_events"] == 2 and m["head_positive_candidates"] == 3
    assert m["trigger_labels"].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert 0.0 <= m["head_top1"] <= 1.0
    # skill instruments (2026-08-03): chance is the top-1 a random head scores on these events
    # (row 0: positives {1,2} of candidates {0,1,2} = 2/3; row 2: {0} of {0,2} = 1/2), and
    # rank_auc is the per-event positives-vs-negatives AUC under the same candidate slices.
    with torch.no_grad():
        sc_m = heads.scores(store, rep)
        a0 = rank_auc(sc_m[0, [0, 1, 2]], torch.tensor([0.0, 1.0, 1.0]))
        a2 = rank_auc(sc_m[2, [0, 2]], torch.tensor([1.0, 0.0]))
    assert abs(m["head_chance"] - (2 / 3 + 1 / 2) / 2) < 1e-6, "chance = mean positives/candidates"
    assert abs(m["head_rank_auc"] - (a0 + a2) / 2) < 1e-6, "auc = mean per-event rank AUC"
    assert m["margin_scores"].shape == (B,) and m["margin_scores"].isfinite().all()
    (L_nce + L_trig).backward()
    assert h.grad is None, "head losses must not backprop into the model (detached inputs)"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in heads.parameters())
    plan = propose_plan(heads, store, rep, [(0, torch.tensor([0, 4, 8])), (1, torch.tensor([4, 8]))], C, k=2)
    assert len(plan) == 2 and all(len(s) <= 2 for _, s in plan)
    with torch.no_grad():
        sc = heads.scores(store, rep)
    b0 = plan[0][1]
    assert sc[0, b0[0] // C] >= sc[0, b0[1] // C], "proposals must be score-ordered"
    assert rank_auc(torch.tensor([0.9, 0.1, 0.8, 0.2]), torch.tensor([1.0, 0.0, 1.0, 0.0])) == 1.0
    assert rank_auc(torch.tensor([0.5, 0.5]), torch.tensor([1.0, 0.0])) == 0.5, \
        "tied scores take mid-ranks: a tied positive/negative pair reads 0.5, not 0 or 1"
    print("retrieval heads ok (teacher losses, detached grads, score-ordered proposals)")


def test_field_null_and_tau():
    """Recovery v3 acceptance statistics, gap-test form (2026-07-24): the field-null bar
    accepts <= ~alpha of pure-noise fields under NORMAL **and** FAT-TAILED/SKEWED nulls (the
    old normal-MAD calibration passed 15-26 junk candidates per row on the XL collapse's
    fat-tailed fields), still accepts a planted causal outlier, the diffuse-passing A-guard
    fires on a bimodal broken-reader field, and calibrate_tau returns a threshold meeting the
    precision target, +inf at cold start."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from parallel_train import field_null_bar
    from needle_task.retrieval import calibrate_tau
    g = torch.Generator().manual_seed(0)
    for name, draw in (
            ("normal", lambda: torch.randn(40, generator=g) * 0.05 + 1.0),
            ("t4", lambda: torch.randn(40, generator=g)
             / (sum(torch.randn(40, generator=g) ** 2 for _ in range(4)) / 4).sqrt()),
            ("exp_left", lambda: torch.rand(40, generator=g).clamp(min=1e-9).log()),
            ("lognormal_left", lambda: -torch.randn(40, generator=g).mul(0.8).exp())):
        hits = sum(bool(float(r.min()) < field_null_bar(r, 0.05))
                   for r in (draw() for _ in range(300)))
        assert hits / 300 <= 0.10, f"{name} null accept rate {hits / 300:.2f} > ~alpha=0.05"
    row = torch.randn(40, generator=g) * 0.05 + 1.0
    row[7] = 0.2                                              # causal outlier far below the bulk
    assert float(row.min()) < field_null_bar(row, 0.05), "planted outlier must be accepted"
    for sigma in (0.02, 0.05):                                # L-scale healthy fields: junk clusters
        big = torch.randn(350, generator=g) * sigma + 0.6     # tightly; the real needle effect
        big[13] = 0.04                                        # (0.6 -> 0.04) must clear the bar
        assert 0.04 < field_null_bar(big, 0.05), f"planted needle rejected at sigma={sigma}"
    # The XL failure shape — a tight bulk with a dense low SHELF (30 junk "helpers"): the
    # spacing bar must reject it STRUCTURALLY (no cliff within j <= J -> -inf, nothing passes;
    # the old normal-MAD bar passed 15-26 of these per row). The diffuse A-guard remains as
    # the belt for the relative-bar-only paths (rows where accept_alpha does not apply).
    shelf = torch.randn(350, generator=g) * 0.005 + 1.6
    shelf[:30] = torch.linspace(1.48, 1.52, 30)
    assert int((shelf < field_null_bar(shelf, 0.05)).sum()) == 0, "shelf field must pass nothing"
    # multi-needle rows: a 4-strong TRUE positive set across a cliff must still be detected
    multi = torch.randn(350, generator=g) * 0.05 + 0.6
    multi[:4] = torch.tensor([0.05, 0.09, 0.13, 0.17])
    bar = field_null_bar(multi, 0.05)
    assert 0.17 < bar < 0.4, f"4-needle cliff must pass all four (bar={bar:.3f})"
    logits = [i / 100 for i in range(100)]
    labels = [1.0 if i >= 60 else 0.0 for i in range(100)]    # top 40 logits are all accepts
    tau = calibrate_tau(list(zip(logits, labels)), 0.8)
    kept = [(lo, la) for lo, la in zip(logits, labels) if lo >= tau]
    assert tau < float("inf") and sum(la for _, la in kept) / len(kept) >= 0.8
    assert calibrate_tau([(0.0, 1.0)] * 10, 0.8) == float("inf"), "cold start must stay silent"
    from needle_task.retrieval import calibrate_platt
    thr = calibrate_platt(list(zip(logits, labels)))          # 0.5-rule: crossover near the class
    assert 0.40 < thr < 0.70, f"Platt threshold {thr} far from the class boundary (0.6)"
    assert calibrate_platt([(0.0, 1.0)] * 10) == float("inf"), "cold start must stay silent"
    assert calibrate_platt([(float(i), 0.0) for i in range(40)]) == float("inf")
    assert calibrate_platt([(float(i), 1.0) for i in range(40)]) == float("-inf")
    anti = [(float(i), 1.0 if i < 20 else 0.0) for i in range(40)]
    assert calibrate_platt(anti) == float("inf"), "anti-correlated logits carry no usable signal"
    from needle_task.retrieval import fit_platt, ucb_fire_rate
    g0 = torch.Generator().manual_seed(3)
    def window(n):                                             # noisy separable outcomes around g = 0
        gs = torch.randn(n, generator=g0).tolist()
        return [(g, 1.0 if (g + 0.3 * torch.randn(1, generator=g0).item()) > 0 else 0.0, 1.0) for g in gs]
    assert fit_platt(window(16)) is None, "below min_n must stay cold"
    small, big = fit_platt(window(40)), fit_platt(window(400))
    q = torch.tensor([-1.0, 1.5])
    r_small, r_big = ucb_fire_rate(small, q), ucb_fire_rate(big, q)
    assert float(r_big[1]) > 0.8 and float(r_big[0]) < 0.5, "large window: near-greedy rates"
    assert float(r_small[0]) > float(r_big[0]), "optimism must SHRINK as the window grows"
    assert (0 <= r_small).all() and (r_small <= 1).all()
    weighted = [(g, y, 0.05) for g, y, _ in window(64)]        # low-propensity rows up-weighted
    fw = fit_platt(weighted)
    assert fw is not None and 0 < fw["tau"] < 2.0 or fw["tau"] == float("inf")
    print("field-null bar + tau/platt/ucb calibration ok")


def test_head_decide():
    """Recovery v3 flush: explore-flagged rows (and, at trust 0, every row) take the sweep
    regime; sweep outcomes populate rstate's tau pairs; tau stays +inf below min_n; at
    trust 1 with no explore flags, nothing sweeps and rstate stays untouched (the heads
    never grade their own homework)."""
    import argparse
    from collections import deque
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import flush_recovery
    from needle_task.retrieval import RetrievalHeads
    from needle_task.ssa_parallel import TokenScorer
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=4, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    rheads = RetrievalHeads(cfg.d_model, cfg.d_model, d_r=16)
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -6:-1] = True
    spans = [((0, 4),)] * ids.size(0)
    args = argparse.Namespace(recovery_trigger=-1.0, recovery_max=0, recovery_frac=0.5,
                              recovery_accept=0.9, search_rows=64, search_topk=0, search_first=0,
                              search_spread=0, search_fallback=1, credit_step="both",
                              grad_checkpoint=False, placebo_rows=2, head_decide=True,
                              retrieve_propose=1, accept_horizon=0, summary_source="mean",
                              accept_alpha=0.05, corrected_weight=1.0, trust_ema=0.9,
                              trigger_precision=0.8, audit_every=8)
    flags = torch.tensor([False, False, True, True])
    buf = [(ids, amask, spans, flags)]
    rstate = {"tau": float("inf"), "trust": 0.0, "pairs": deque(maxlen=512), "fl": 1, "exp_acc": 0.0}
    out = flush_recovery(model, scorer, buf, args, cfg.chunk_size, ids.device, norm_n=8,
                         rheads=rheads, rstate=rstate)
    L, L_corr, L_conf, n_conf, nr, red, ntrue, nbuf, alive, L_hd, hm = out
    assert L.dim() == 0 and L_corr.dim() == 0 and nbuf == 4 and hm is not None
    assert len(rstate["pairs"]) == 4, "trust 0 -> every row sweeps -> 4 independent outcomes"
    assert rstate["tau"] == float("inf"), "tau must stay silent below min_n outcomes"
    assert 0.0 <= rstate["trust"] <= 1.0
    buf = [(ids, amask, spans, torch.zeros(4, dtype=torch.bool))]
    rstate2 = {"tau": float("inf"), "trust": 1.0, "pairs": deque(maxlen=512), "fl": 1, "exp_acc": 0.0}
    flush_recovery(model, scorer, buf, args, cfg.chunk_size, ids.device, norm_n=8,
                   rheads=rheads, rstate=rstate2)
    assert len(rstate2["pairs"]) == 0, "trust 1 + no explore flags -> nothing sweeps"
    print("head-decide flush ok (sweep regime routing + rstate independence)")


def test_heads_v31():
    """v3.1 heads (SetReadout + store margins): z keeps the v3.0 shape; the set readout is
    PERMUTATION-INVARIANT over memory slots (they're unordered) and zero on empty memory;
    store_margins masks residents/evicted correctly (hand-built case) and reads 0 where a
    side is empty; trigger_features widens the trigger input by 2 for v31 and is the
    identity for v30; the v31 flush runs end-to-end."""
    import argparse
    from collections import deque
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import flush_recovery
    from needle_task.retrieval import RetrievalHeads, position_reps, store_margins, trigger_features
    from needle_task.ssa_parallel import TokenScorer, frozen_features
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=3, L=48)
    heads = RetrievalHeads(cfg.d_model, cfg.d_model, d_r=16, arch="v31")
    mem, _ = solve_mask(model, ids, "conv")
    _, h = forward_parallel(model, ids, mem, return_h=True)
    store = heads.summaries(frozen_features(model, ids, "tokens").mean(2))
    z_plain = position_reps(heads, store, h, mem)
    z = position_reps(heads, store, h, mem, grad_checkpoint=True)
    torch.testing.assert_close(z, z_plain)
    assert z.shape == (3, 48, cfg.d_model + 16) and z.isfinite().all()
    import dataclasses
    perm = torch.randperm(mem.residents.size(-1))              # shuffle memory slots
    mem2 = dataclasses.replace(mem, residents=mem.residents[..., perm], valid=mem.valid[:, perm])
    torch.testing.assert_close(z, position_reps(heads, store, h, mem2))
    mem0 = dataclasses.replace(mem, valid=torch.zeros_like(mem.valid))
    z0 = position_reps(heads, store, h, mem0)
    assert (z0[..., cfg.d_model:] == 0).all(), "empty memory must read zeros"
    zt = trigger_features(heads, z, store, mem, cfg.window_chunks)
    assert zt.shape[-1] == z.shape[-1] + 2 and heads.trigger(zt).shape == (3, 48, 1)
    (heads.trigger(zt).sum() + heads.query(z).sum()).backward()   # step 0 has empty memory:
    for n, p in heads.named_parameters():                         # grads must be NaN-free
        assert p.grad is None or torch.isfinite(p.grad).all(), f"non-finite grad in {n}"
    heads.zero_grad()
    v30 = RetrievalHeads(cfg.d_model, cfg.d_model, d_r=16)
    assert trigger_features(v30, z, store, mem, cfg.window_chunks) is z

    class FakeMem:                                             # hand case: T=4 steps, M=1 slot
        residents = torch.tensor([[[0], [0], [0], [2]]])       # chunk 0 resident; then chunk 2
        valid = torch.tensor([[False], [True], [True], [True]])
    u = torch.zeros(1, 4, 3); u[0, :, 0] = 1.0                 # every position queries chunk 0
    st = torch.eye(3)[None] * 3.0 ** 0.5                       # orthonormal store (scale kills /sqrt(d))
    m = store_margins(u, st, FakeMem, w=1)                     # C = L//T = 1
    assert m.shape == (1, 4, 2)
    assert m[0, 0].tolist() == [0.0, 0.0], "step 0: nothing seen, nothing resident"
    assert m[0, 1].tolist() == [0.0, 1.0], "step 1: chunk 0 resident (match 1), nothing evicted"
    assert m[0, 3].tolist() == [1.0, 0.0], "step 3: chunk 0 evicted (match 1), resident 2 mismatch"

    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -6:-1] = True
    args = argparse.Namespace(recovery_trigger=-1.0, recovery_max=0, recovery_frac=0.5,
                              recovery_accept=0.9, search_rows=64, search_topk=0, search_first=0,
                              search_spread=0, search_fallback=1, credit_step="both",
                              grad_checkpoint=True, placebo_rows=2, head_decide=True,
                              retrieve_propose=1, accept_horizon=0, summary_source="mean",
                              accept_alpha=0.05, corrected_weight=1.0, trust_ema=0.9,
                              trigger_precision=0.8, audit_every=8)
    buf = [(ids, amask, [((0, 4),)] * 3, torch.tensor([False, True, True]))]
    rstate = {"tau": float("inf"), "trust": 0.0, "pairs": deque(maxlen=512), "fl": 1, "exp_acc": 0.0}
    L, L_corr, L_conf, *_ , L_hd, hm = flush_recovery(model, scorer, buf, args, cfg.chunk_size, ids.device,
                                                      norm_n=8, rheads=heads, rstate=rstate)
    assert L.dim() == 0 and L_corr.dim() == 0 and L_conf.dim() == 0 and torch.isfinite(L_hd) and hm is not None
    assert len(rstate["pairs"]) == 3, "trust 0 -> all rows sweep under v31 too"
    print("v3.1 heads ok (set readout invariance, margins, trigger widening, flush)")


def test_heads_v32():
    """v32 heads (SetReadoutV32 + the unchanged v3.1 store margins): the projected hidden joins
    the mix AS A TOKEN and the read is that token's own output, so the SET representation itself
    becomes query-dependent — v3.1 mixes the residents before the hidden is ever seen and can
    therefore only express query-INDEPENDENT structure (redundancy, coverage), never "this
    resident is redundant GIVEN what the model needed here". Asserted: z keeps the v3.0 shape and
    the grad-checkpoint path (mandatory at scale — the mix is per POSITION, C x v3.1's work) is
    exact; permutation invariance over the unordered slots survives the appended token; the
    read's dependence on the set is genuinely query-CONDITIONED, while v3.1's read factors
    exactly through one hidden-free mixed set (the regression guard on that limitation);
    empty-memory steps read exact zeros and backprop through them stays finite (the v3.1 NaN
    regression); trigger widening, nomination, the flush and a --head-arch v32 CLI run work."""
    import argparse
    import dataclasses
    import subprocess
    from collections import deque
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import flush_recovery
    from needle_task.retrieval import (RetrievalHeads, nominate, position_reps, store_margins,
                                       trigger_features)
    from needle_task.ssa_parallel import TokenScorer, frozen_features
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=3, L=48)
    d, dr = cfg.d_model, 16
    heads = RetrievalHeads(d, d, d_r=dr, arch="v32")
    mem, _ = solve_mask(model, ids, "conv")
    _, h = forward_parallel(model, ids, mem, return_h=True)
    B, T, C, _ = h.shape
    sumv = frozen_features(model, ids, "tokens").mean(2)
    store = heads.summaries(sumv)
    z_plain = position_reps(heads, store, h, mem)
    z = position_reps(heads, store, h, mem, grad_checkpoint=True)
    torch.testing.assert_close(z, z_plain)                     # v32 rides v3.1's checkpoint
    assert z.shape == (3, 48, d + dr) and z.isfinite().all()
    perm = torch.randperm(mem.residents.size(-1))              # shuffle memory slots
    mem2 = dataclasses.replace(mem, residents=mem.residents[..., perm], valid=mem.valid[:, perm])
    torch.testing.assert_close(z, position_reps(heads, store, h, mem2))
    mem0 = dataclasses.replace(mem, valid=torch.zeros_like(mem.valid))
    assert (position_reps(heads, store, h, mem0)[..., d:] == 0).all(), "empty memory must read zeros"
    zt = trigger_features(heads, z, store, mem, cfg.window_chunks)
    assert zt.shape[-1] == z.shape[-1] + 2 and heads.trigger(zt).shape == (3, 48, 1)
    mg = zt[..., -2:].detach()
    assert mg.isfinite().all() and float(mg.abs().sum()) > 0, "store margins must be live"
    pm = torch.zeros(3, 48, dtype=torch.bool); pm[:, 8:-1] = True
    tr, anchors = nominate(heads, zt, pm)
    assert tr.isfinite().all() and pm[torch.arange(3), anchors].all()
    assert store_margins(heads.query(z), store, mem, cfg.window_chunks).isfinite().all()
    (heads.trigger(zt).sum() + heads.query(z).sum()).backward()    # step 0 has empty memory:
    for n, p in heads.named_parameters():                          # grads must be NaN-free
        assert p.grad is None or torch.isfinite(p.grad).all(), f"non-finite grad in {n}"
    heads.zero_grad()

    # THE point of v32: how the read depends on the SET must itself depend on the query. Two
    # hiddens x two sets — a query-independent set contribution would make the two differences
    # coincide. NOTE v3.1 is only NEARLY additive here (its read softmax sits near uniform at
    # init); its cross-attention weights are query-dependent too, so additivity is not a
    # structural property of v3.1 and is not asserted as one — the exact structural statement is
    # the factorization below. The measured init separation is ~300x, so 10x is a safe bar.
    v31 = RetrievalHeads(d, d, d_r=dr, arch="v31")
    st31, h2 = v31.summaries(sumv), h[torch.tensor([2, 0, 1])]     # swap rows -> different hiddens
    pi = torch.randperm(store.size(1))                             # shuffle -> a different set
    def interaction(hd, st):
        rd = lambda hh, ss: position_reps(hd, ss, hh, mem)[..., d:].detach()
        da, db = rd(h, st) - rd(h, st[:, pi]), rd(h2, st) - rd(h2, st[:, pi])
        return float((da - db).norm() / (da.norm() + db.norm()))
    r32, r31 = interaction(heads, store), interaction(v31, st31)
    assert r32 > 1e-2 and r32 > 10 * r31, \
        f"v32's set contribution must be query-CONDITIONED (v32 {r32:.5f} vs v31 {r31:.5f})"
    # v3.1's limitation as an EXACT identity: its read factors through ONE hidden-free mixed set,
    # so the same set representation serves every query. Rebuild that mix with no reference to any
    # hidden and reproduce BOTH hiddens' v3.1 reads from it — a factorization v32 cannot admit.
    sr, M = v31.set_read, mem.residents.size(-1)
    ks = torch.cat([sr.null.expand(B * T, 1, dr),
                    st31.gather(1, mem.residents.clamp(min=0).reshape(B, -1)[..., None]
                                .expand(-1, -1, dr)).view(B * T, M, dr)], dim=1)
    pad = torch.cat([torch.zeros(B * T, 1, dtype=torch.bool),
                     ~mem.valid[None].expand(B, -1, -1).reshape(B * T, M)], dim=1)
    mixed = ks + sr.mix(sr.ln1(ks), sr.ln1(ks), sr.ln1(ks), key_padding_mask=pad)[0]
    mixed = mixed + sr.mlp(sr.ln2(mixed))                          # query-INDEPENDENT set repr
    for hh in (h, h2):
        q = sr.h2q(hh.detach().reshape(B, T * C, d)).view(B * T, C, dr)
        r = sr.read(q, mixed, mixed, key_padding_mask=pad)[0].reshape(B, T, C, dr)
        r = r.masked_fill((~mem.valid.any(1))[None, :, None, None], 0.0).reshape(B, T * C, dr)
        torch.testing.assert_close(r, position_reps(v31, st31, hh, mem)[..., d:])

    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -6:-1] = True
    args = argparse.Namespace(recovery_trigger=-1.0, recovery_max=0, recovery_frac=0.5,
                              recovery_accept=0.9, search_rows=64, search_topk=0, search_first=0,
                              search_spread=0, search_fallback=1, credit_step="both",
                              grad_checkpoint=True, placebo_rows=2, head_decide=True,
                              retrieve_propose=1, accept_horizon=0, summary_source="mean",
                              accept_alpha=0.05, corrected_weight=1.0, trust_ema=0.9,
                              trigger_precision=0.8, audit_every=8)
    buf = [(ids, amask, [((0, 4),)] * 3, torch.tensor([False, True, True]))]
    rstate = {"tau": float("inf"), "trust": 0.0, "pairs": deque(maxlen=512), "fl": 1, "exp_acc": 0.0}
    L, L_corr, L_conf, *_, L_hd, hm = flush_recovery(model, scorer, buf, args, cfg.chunk_size,
                                                     ids.device, norm_n=8, rheads=heads, rstate=rstate)
    assert L.dim() == 0 and L_corr.dim() == 0 and L_conf.dim() == 0 and torch.isfinite(L_hd) and hm is not None
    assert len(rstate["pairs"]) == 3, "trust 0 -> all rows sweep under v32 too"

    root = Path(__file__).resolve().parent.parent          # 1-epoch CPU CLI smoke: the v32 head
    out = subprocess.run(                                  # runs inside the real flush (rec=on)
        [sys.executable, "experiments/token_train.py", "--task", "assoc_recall", "--num-pairs", "8",
         "--num-triggered", "2", "--key-length", "2", "--value-length", "2", "--pair-gap", "0:4",
         "--train-examples", "24", "--batch-size", "8", "--epochs", "1", "--device", "cpu",
         "--n-layers", "1", "--d-model", "32", "--n-heads", "4", "--d-ff", "64", "--chunk-size", "8",
         "--mem-chunks", "2", "--window-chunks", "1", "--scorer-dim", "16", "--scorer-layers", "1",
         "--dropout", "0", "--stage-gate", "0.8", "--stage-max-epochs", "40", "--locality-examples",
         "2", "--generation-examples", "2", "--wandb-mode", "disabled", "--retrieve",
         "--recovery-defer", "2", "--head-decide", "--head-arch", "v32", "--retrieve-propose", "1",
         "--placebo-rows", "2", "--accept-alpha", "0.05", "--grad-checkpoint"],
        cwd=root, capture_output=True, text=True)
    assert out.returncode == 0, f"v32 smoke failed:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}"
    assert "final_generation_exact" in out.stdout and "rec=on" in out.stdout
    bad = subprocess.run([sys.executable, "experiments/token_train.py", "--head-arch", "v32"],
                         cwd=root, capture_output=True, text=True)
    assert bad.returncode != 0 and "--head-decide" in bad.stderr, "v32 must require --head-decide"
    print(f"v32 heads ok (query-conditioned set: interaction {r32:.4f} vs v31 {r31:.5f}; "
          "perm-invariance, zero-on-empty, finite grads, flush, CLI)")


def test_calibration_roundtrip():
    """DEPLOYMENT calibration persistence (2026-07-28): fit_platt -> save_calibration -> torch.save
    -> load_calibration -> platt_prob must reproduce the pre-save probabilities EXACTLY. Until now
    this fit lived only in the trainer's in-memory rstate and died with the process, so a loaded
    trigger head emitted a raw logit with no scale to threshold — the thing that was being thrown
    away. Also: the blob is JSON-inspectable, p_hat carries no UCB optimism (deployment thresholds
    a belief, it does not explore), and cold start / older checkpoints load as None."""
    import json
    import tempfile
    from needle_task.retrieval import (fit_platt, load_calibration, platt_prob, save_calibration,
                                       ucb_fire_rate)
    g = torch.Generator().manual_seed(11)
    pairs = [(x, 1.0 if x + 0.3 * float(torch.randn(1, generator=g)) > 0 else 0.0, 1.0)
             for x in torch.randn(200, generator=g).tolist()]
    fit = fit_platt(pairs)
    assert fit is not None and fit["a"] > 0
    q = torch.tensor([-2.0, -0.5, 0.0, 0.75, 3.0])
    before = platt_prob(fit, q)
    blob = save_calibration({"fit": fit, "pairs": pairs})
    assert blob["n_pairs"] == 200 and json.loads(json.dumps(blob)) == blob, "blob must be JSON-clean"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ck.pt"
        torch.save({"model_state_dict": {}, "trigger_calibration": blob}, path)
        back = load_calibration(path)                          # a path or an already-loaded dict
        assert load_calibration(torch.load(path, weights_only=False))["a"] == back["a"]
    assert torch.equal(platt_prob(back, q), before), "calibration did not survive the round trip"
    assert back["Hinv"].shape == (2, 2) and torch.equal(back["Hinv"], fit["Hinv"])
    assert (before <= ucb_fire_rate(fit, q) + 1e-12).all(), "p_hat must be the optimism-free rate"
    assert save_calibration(None) is None and save_calibration({"fit": None}) is None
    assert load_calibration({"model_state_dict": {}}) is None   # cold start / pre-2026-07-28 run
    print(f"calibration round-trip ok (a={fit['a']:+.3f} tau={fit['tau']:+.3f}, n=200)")


def test_retrieval_cosine():
    """The deployment SELECTOR: cosine against the summary store. Matches a manual reference, is
    SCALE-INVARIANT in both arguments (scaling the query, or any single store row, leaves the
    ranking untouched) and guards zero norms. Scale invariance is the whole reason the selector is
    not RetrievalHeads.scores: a fixed threshold / top-k cannot ride on the dot product, whose
    magnitude drifts with training exactly like the raw trigger logit's."""
    from needle_task.retrieval import retrieval_cosine
    torch.manual_seed(0)
    store, q = torch.randn(3, 7, 5), torch.randn(3, 5)
    cos = retrieval_cosine(store, q)
    ref = torch.stack([torch.stack([F.cosine_similarity(store[b, t], q[b], dim=0) for t in range(7)])
                       for b in range(3)])
    torch.testing.assert_close(cos, ref)
    torch.testing.assert_close(retrieval_cosine(store, q * 7.5), cos)     # query scale: no effect
    scaled = store.clone(); scaled[1, 4] *= 12.0
    torch.testing.assert_close(retrieval_cosine(scaled, q), cos)          # store-row scale: none
    dot, dot_s = (torch.einsum("btd,bd->bt", s, q) for s in (store, scaled))
    assert not torch.allclose(dot, dot_s), "the dot product moves with scale (the contrast)"
    z = retrieval_cosine(torch.zeros(1, 2, 4), torch.zeros(1, 4))
    assert torch.equal(z, torch.zeros(1, 2)) and z.isfinite().all(), "zero norms must read 0"
    mixed = torch.randn(1, 3, 4); mixed[0, 1] = 0.0
    assert float(retrieval_cosine(mixed, torch.randn(1, 4))[0, 1]) == 0.0
    print("retrieval cosine ok (reference match, scale invariance, zero-norm guard)")


def test_infer_with_heads():
    """DEPLOYMENT head-driven retrieval (the executable k-knob): k=0 is bit-identical to the plain
    bounded-memory forward and makes NO head call at all (the compact vertex must cost exactly
    nothing); k>=1 with a rigged store readmits the chunk the query direction points at; the
    label-free verify guard reverts a row whose readmission worsens self-NLL and keeps it when it
    improves; the uncalibrated fallback runs and FLAGS itself; and the diag counters are
    internally consistent (readmitted + reverted <= fired)."""
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    import parallel_train as pt
    from needle_task.retrieval import RetrievalHeads, chunk_visibility, fit_platt
    from needle_task.ssa_parallel import TokenScorer, frozen_features
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=3, L=48)
    model.scorer = torch.nn.Identity(); model.eval()
    scorer = TokenScorer(cfg, dim=16, layers=1).eval()
    dr = 16
    heads = RetrievalHeads(cfg.d_model, cfg.d_model, d_r=dr).eval()
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -6:-1] = True
    feats = frozen_features(model, ids, "tokens")
    mem = sweep_decisions(scorer, feats, feats.size(1), cfg)
    C, B, Tc = cfg.chunk_size, ids.size(0), mem.residents.size(1)
    args = argparse.Namespace(summary_source="mean", infer_fire_p=0.5, search_rows=64,
                              recovery_trigger=0.5, recovery_accept=0.9, infer_trigger=None)
    run = lambda **kw: pt.infer_with_heads(model, scorer, heads, ids, amask, mem, C, args,
                                           ids.device, **kw)

    plain = forward_parallel(model, ids, mem)
    hits = []                                                  # any head module firing at all
    hooks = [m.register_forward_hook(lambda *a: hits.append(1))
             for m in (heads.sum_proj, heads.query, heads.trigger, heads.res_q)]
    lg, nf, nr, diag = run(topk=0)
    assert torch.equal(lg, plain) and (nf, nr) == (0, 0), "k=0 must be plain bounded-memory SSA"
    assert diag["store"] is None and not hits, "k=0 must build no store and call no head"
    lg1, nf1, nr1, diag1 = run(topk=1)
    assert hits and diag1["store"] == (B, Tc, dr) and diag1["uncalibrated"], "no fit -> flagged"
    for hk in hooks:
        hk.remove()

    # Rigged store: a FIXED query direction u (patched head) and a store whose target chunk is u
    # while every other chunk is -u, so cosine can only pick the target. The anchor is pinned by a
    # position-increasing trigger (nominate max-pools, so the anchor is the LAST predicting
    # position), which makes the retrievable set below exactly reproducible in the test.
    u = torch.zeros(dr); u[0] = 1.0

    class Const(torch.nn.Module):                              # the fixed search direction
        def forward(self, x):
            return u.expand(x.shape[:-1] + (dr,))

    class Ramp(torch.nn.Module):                               # increasing in position
        def forward(self, x):
            return torch.arange(x.size(-2), dtype=x.dtype).expand(x.shape[:-1])[..., None]

    heads.query, heads.trigger = Const(), Ramp()
    pm = torch.zeros_like(amask); pm[:, :-1] = amask[:, 1:]
    anchor = int(pm[0].nonzero()[-1])                          # every row shares the same amask
    ev, _ = chunk_visibility(mem, Tc, cfg.window_chunks)
    cand = ev[:, min(anchor // C, Tc - 1)] & (torch.arange(Tc)[None] < anchor // C - cfg.window_chunks)
    assert bool(cand.all(0).any()), "test setup needs a chunk evicted in every row at the anchor"
    tgt = int(cand.all(0).nonzero()[0])
    store = -u.expand(B, Tc, dr).clone(); store[:, tgt] = u
    _, nf2, nr2, diag2 = run(topk=1, store=store, verify=False)
    assert nf2 == B and nr2 == B, "every row fires (trigger patched) and readmits (verify off)"
    assert abs(diag2["cos_mean"] - 1.0) < 1e-5, "the accepted pick must be the rigged chunk"

    # The label-free guard, made deterministic: patch self_nll so the readmitted forward scores
    # strictly WORSE (first call = the step-1 baseline, later calls = the candidates).
    orig, n = pt.self_nll, {"c": 0}
    def staged(better):
        def f(logits, amask_):
            n["c"] += 1
            v = 0.0 if (n["c"] == 1) != better else 1.0        # base vs candidate ordering
            return torch.full((logits.size(0),), v)
        return f
    try:
        pt.self_nll = staged(False)                            # candidates worse -> revert every row
        lgw, nfw, nrw, dw = run(topk=1, store=store, verify=True)
        assert (nrw, dw["reverted"]) == (0, nfw) and torch.equal(lgw, plain), "worse must revert"
        n["c"] = 0
        pt.self_nll = staged(True)                             # candidates better -> keep every row
        lgb, nfb, nrb, db = run(topk=1, store=store, verify=True)
        assert (nrb, db["reverted"]) == (nfb, 0) and not torch.equal(lgb, plain), "better must keep"
    finally:
        pt.self_nll = orig

    fit = fit_platt([(x, 1.0 if x > 0 else 0.0, 1.0)
                     for x in torch.randn(64, generator=torch.Generator().manual_seed(5)).tolist()])
    for k in (1, 4):
        for fitted in (None, fit):
            _, nf3, nr3, d3 = run(topk=k, store=store, fit=fitted)
            assert d3["uncalibrated"] == (fitted is None)
            assert nr3 + d3["reverted"] <= nf3 <= d3["rows"] == B, f"counters inconsistent: {d3}"
            assert d3["fired"] == nf3 and d3["readmitted"] == nr3
    print("infer_with_heads ok (k=0 identity + no head calls, rigged pick, verify guard, counters)")


def test_checkpoint_carries_the_trigger_calibration_slot():
    """A real (tiny) v3 run saves a checkpoint that must carry the trigger_calibration key. 1 epoch
    cannot reach fit_platt's min_n, so this also exercises the cold-start path a fresh checkpoint hits."""
    import subprocess
    import tempfile
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as td:
        train = subprocess.run(
            [sys.executable, "experiments/token_train.py", "--task", "assoc_recall", "--num-pairs", "8",
             "--num-triggered", "2", "--key-length", "2", "--value-length", "2", "--pair-gap", "0:4",
             "--train-examples", "24", "--batch-size", "8", "--epochs", "1", "--device", "cpu",
             "--n-layers", "1", "--d-model", "32", "--n-heads", "4", "--d-ff", "64", "--chunk-size", "8",
             "--mem-chunks", "2", "--window-chunks", "1", "--scorer-dim", "16", "--scorer-layers", "1",
             "--dropout", "0", "--locality-examples", "2", "--generation-examples", "2",
             "--wandb-mode", "disabled", "--retrieve", "--recovery-defer", "2", "--head-decide",
             "--retrieve-propose", "1", "--infer-topk", "1", "--save-dir", td, "--wandb-name", "kk"],
            cwd=root, capture_output=True, text=True)
        assert train.returncode == 0, f"train failed:\n{train.stdout[-2000:]}\n{train.stderr[-2000:]}"
        ck = torch.load(Path(td) / "kk.pt", map_location="cpu", weights_only=False)
        assert "trigger_calibration" in ck, "checkpoint must carry the calibration slot"
        assert ck["trigger_calibration"] is None, "1 epoch is below min_n: cold start saves None"
        assert ck["args"]["infer_topk"] == 1 and ck["args"]["infer_fire_p"] == 0.5
    print("calibration slot saved ok")


def test_scorer_ema_target():
    """EMA target scorer division of labor (phi-bar = behavior, phi = online): token_step's
    membership is the TARGET's sweep; sel_d/sel_scores stay online (grad reaches phi, never
    phi-bar); sel_d_beh is exactly softmax(-target scores / temp) with no grad; and
    counterfactual_credit with sel_d_beh ranks the VICTIM by the behavior policy while
    gradients flow only to the online tensors."""
    import argparse
    import copy
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import token_step
    from parallel_train import counterfactual_credit
    from needle_task.ssa_parallel import TokenScorer, frozen_features
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=3, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    target = copy.deepcopy(scorer)                             # grad-capable HERE to prove nothing reaches it
    with torch.no_grad():                                      # diverge the online scorer from the target
        for p in scorer.parameters():
            p.add_(.05 * torch.randn_like(p))  # keep softmax unsaturated so its gradient is testable
    feats = frozen_features(model, ids, "tokens").detach()
    m_t = sweep_decisions(target, feats, feats.size(1), cfg)
    m_o = sweep_decisions(scorer, feats, feats.size(1), cfg)
    assert not torch.equal(m_t.decisions, m_o.decisions), "perturbation must actually change the policy"
    lg, mem, sel_d, sel_ids, sel_scores, sel_d_beh = token_step(
        model, scorer, ids, return_scores=True, scorer_target=target, return_behavior=True)
    assert torch.equal(mem.decisions, m_t.decisions), "membership must be the TARGET's sweep"
    with torch.no_grad():
        sb = batched_scorer(target, frozen_features(model, ids, "tokens"), mem, cfg)
    torch.testing.assert_close(sel_d_beh, torch.softmax(-sb / cfg.ste_temp, -1).permute(1, 0, 2))
    assert not sel_d_beh.requires_grad, "the behavior softmax must carry no grad"
    probe = (sel_d * torch.arange(sel_d.size(-1))).sum()  # nonconstant probe even near uniform
    g_on = torch.autograd.grad(probe, tuple(scorer.parameters()), retain_graph=True, allow_unused=True)
    assert any(g is not None and g.abs().sum() > 0 for g in g_on), "sel_d must be the ONLINE scorer's"
    g_tg = torch.autograd.grad(probe, tuple(target.parameters()), retain_graph=True, allow_unused=True)
    assert all(g is None for g in g_tg), "no grad may reach the target"
    _, mem2, *_ = token_step(model, scorer, ids, return_scores=True, return_behavior=True)
    assert torch.equal(mem2.decisions, m_o.decisions), "no target -> the online scorer still sweeps"

    # counterfactual_credit: the pairwise victim follows sel_d_beh; grads only to online tensors.
    C = 4
    mem1 = Membership(torch.zeros(1, 1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool),
                      torch.tensor([[[0, 1, 2]]]), torch.tensor([[[0, 2]]]), torch.tensor([[1]]))
    on = torch.tensor([[[-2.0, 2.0, 0.0]]], requires_grad=True)    # online most-droppable: chunk 0
    beh = torch.tensor([[[0.0, 2.0, -2.0]]], requires_grad=True)   # behavior most-droppable: chunk 2
    idsl = mem1.cands.permute(1, 0, 2) * C
    args = argparse.Namespace(credit_step="evict", credit_advantage="relative", ste_temp=1.0)
    loss_b = counterfactual_credit(torch.softmax(-on, -1), idsl, on, mem1, [(0, C, 1.0)],
                                   torch.tensor([2.0]), C, args, sel_d_beh=torch.softmax(-beh, -1))
    torch.testing.assert_close(loss_b, F.softplus(torch.tensor(-2.0)))   # victim = chunk 2 (behavior)
    loss_o = counterfactual_credit(torch.softmax(-on, -1), idsl, on, mem1, [(0, C, 1.0)],
                                   torch.tensor([2.0]), C, args)
    torch.testing.assert_close(loss_o, F.softplus(torch.tensor(-4.0)))   # default victim = chunk 0 (online)
    g_on, g_beh = torch.autograd.grad(loss_b, (on, beh), allow_unused=True)
    assert g_on is not None and g_on.abs().sum() > 0, "credit must reach the online scores"
    assert g_beh is None, "credit must NOT reach the behavior policy"
    print("EMA target scorer ok (target sweeps + counterfactuals, online grads, behavior victim)")


def test_ema_ecur_cli_smoke():
    """1-epoch CPU end-to-end: --curriculum-evict + --scorer-ema-decay together on a tiny assoc
    config — the E-rung ladder prints, the run trains and evaluates under the target policy
    without flag/assert errors, and the checkpoint carries scorer_ema_state_dict."""
    import subprocess
    import tempfile
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as td:
        cmd = [sys.executable, "experiments/token_train.py", "--task", "assoc_recall",
               "--num-pairs", "8", "--num-triggered", "2", "--key-length", "2", "--value-length", "2",
               "--pair-gap", "0:4", "--train-examples", "24", "--batch-size", "8", "--epochs", "1",
               "--device", "cpu", "--n-layers", "1", "--d-model", "32", "--n-heads", "4", "--d-ff", "64",
               "--chunk-size", "8", "--mem-chunks", "2", "--window-chunks", "1",
               "--scorer-dim", "16", "--scorer-layers", "1", "--dropout", "0",
               "--curriculum-evict", "--stage-gate", "0.8", "--stage-max-epochs", "40",
               "--scorer-ema-decay", "0.9", "--wandb-mode", "disabled",
               "--locality-examples", "2", "--generation-examples", "2", "--save-dir", td]
        out = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        assert out.returncode == 0, f"smoke failed:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}"
        assert "curriculum stages:" in out.stdout, "the E-rung stage ladder must print"
        ck = torch.load(next(Path(td).glob("*.pt")), map_location="cpu", weights_only=False)
        assert "scorer_ema_state_dict" in ck, "checkpoint must carry the EMA target"
    print("EMA + E-curriculum 1-epoch CPU smoke ok")


def test_recency_baseline():
    """Recency FIFO baseline (the dumb-policy control): recency_step builds a valid drop-oldest
    membership with NO scorer, one parallel forward, a finite trainable backbone loss; the
    mask_fn matches; nothing but the backbone gets a gradient."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import recency_step, recency_mask_fn
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=4, L=48)             # C=4, M=4 -> 12 chunks, FIFO keeps last 4
    logits, mem = recency_step(model, ids)
    assert logits.shape[:2] == ids.shape and logits.isfinite().all()
    assert torch.equal(mem.residents, recency_mask_fn(model, ids).residents), "mask_fn must match the step"
    # drop-oldest: every recorded decision is the smallest (oldest) chunk id among that step's candidates
    assert torch.equal(mem.decisions, mem.cands.amin(-1)), "recency must evict the oldest candidate"
    logits.sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print("recency FIFO baseline ok")


def test_evict_sampling_and_confirm():
    """Stochastic eviction + verified-rejection credit:
    temp=0 is bit-identical to argmin; temp>0 is seeded-deterministic, produces a valid
    membership, differs from argmin at high temp, and never drops a protected chunk. The
    confirmation credit fires only on no-accept sweep rows, is positive there, and its
    gradient reaches the scorer."""
    import argparse
    from collections import deque
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import flush_recovery, policy_diagnostics
    from needle_task.retrieval import RetrievalHeads
    from needle_task.ssa_parallel import TokenScorer, frozen_features, sweep_decisions
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=4, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    feats = frozen_features(model, ids, "tokens")
    m0 = sweep_decisions(scorer, feats, feats.size(1), cfg)
    m1 = sweep_decisions(scorer, feats, feats.size(1), cfg, sample_temp=0.0)
    assert torch.equal(m0.decisions, m1.decisions), "temp=0 must be bit-identical to argmin"
    torch.manual_seed(7)
    ma = sweep_decisions(scorer, feats, feats.size(1), cfg, sample_temp=5.0)
    torch.manual_seed(7)
    mb = sweep_decisions(scorer, feats, feats.size(1), cfg, sample_temp=5.0)
    assert torch.equal(ma.decisions, mb.decisions), "sampling must be seed-deterministic"
    assert not torch.equal(ma.decisions, m0.decisions), "high temp should deviate from argmin"
    assert ma.residents.shape == m0.residents.shape and (ma.valid == m0.valid).all()
    d = torch.softmax(-batched_scorer(scorer, feats, ma, cfg), -1).permute(1, 0, 2)
    diag = policy_diagnostics(d, (ma.cands * cfg.chunk_size).permute(1, 0, 2), ma, cfg.chunk_size)
    assert all(torch.isfinite(v) for v in diag.values())
    assert 0 <= diag["policy/greedy_match"] <= 1 and 0 <= diag["policy/drop_entropy_norm"] <= 1
    prot = torch.zeros(ids.size(0), dtype=torch.long)          # protect chunk 0 everywhere
    torch.manual_seed(7)
    mp = sweep_decisions(scorer, feats, feats.size(1), cfg, protect=prot, sample_temp=5.0)
    assert not (mp.decisions == 0).any(), "protected chunk must never be sampled for eviction"

    rheads = RetrievalHeads(cfg.d_model, cfg.d_model, d_r=16)
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -6:-1] = True
    args = argparse.Namespace(recovery_trigger=-1.0, recovery_max=0, recovery_frac=0.5,
                              recovery_accept=0.0, search_rows=64, search_topk=0, search_first=0,
                              search_spread=0, search_fallback=1, credit_step="both",
                              grad_checkpoint=False, placebo_rows=0, head_decide=True,
                              retrieve_propose=1, accept_horizon=0, summary_source="mean",
                              accept_alpha=0.0, corrected_weight=0.0, confirm_weight=2.0,
                              trust_ema=0.9, trigger_rule="ucb", ucb_beta=1.0, ipw_clip=20.0,
                              trigger_precision=0.8, audit_every=8)
    buf = [(ids, amask, [((0, 4),)] * 4, torch.ones(4, dtype=torch.bool))]   # all sweep rows
    rstate = {"tau": float("inf"), "trust": 0.0, "pairs": deque(maxlen=512), "fit": None,
              "fl": 1, "exp_acc": 0.0}
    L, L_corr, L_conf, n_conf, nr, *_ = flush_recovery(model, scorer, buf, args, cfg.chunk_size,
                                                       ids.device, norm_n=8, rheads=rheads, rstate=rstate)
    assert nr == 0, "recovery_accept=0 must reject everything"
    assert n_conf > 0 and float(L_conf) > 0, "no-accept sweeps must produce confirmations"
    L_conf.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in scorer.parameters()), \
        "confirmation credit must reach the scorer"
    print("evict sampling + verified-rejection confirmation ok")


def test_scorer_telemetry():
    """Scorer scale/saturation telemetry (2026-07-28).

    The failure mode under test: argmin(s) is scale-invariant while d = softmax(-s/tau) is NOT,
    so the scorer can inflate ||s|| without moving the policy and silently saturate d. The
    telemetry must SEE that — rms up, entropy down, saturated_frac -> 1 at an unchanged argmin."""
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "experiments"))
    from token_train import SCORER_TELEMETRY_KEYS, scorer_telemetry, token_step
    from needle_task.ssa_parallel import TokenScorer

    torch.manual_seed(0)
    E, B, M1 = 5, 3, 5                                        # synthetic sel_scores [E, B, M+1]
    s = torch.randn(E, B, M1)
    mean = lambda t: dict(zip(SCORER_TELEMETRY_KEYS, (t / (E * B)).tolist()))
    v = mean(scorer_telemetry(s, torch.softmax(-s, -1)))
    assert set(v) == set(SCORER_TELEMETRY_KEYS), "telemetry keys must match the logged names"
    assert 0 <= v["train/drop_entropy"] <= math.log(M1)
    assert 1 / M1 <= v["train/drop_pmax"] <= 1.0
    assert v["train/score_rms"] > 0 and v["train/margin_top2"] >= 0
    assert all(0 <= v[k] <= 1 for k in ("train/slate_tied_frac", "train/slate_saturated_frac"))
    k = 500                                                    # xk: identical policy, dead softmax
    big = mean(scorer_telemetry(s * k, torch.softmax(-s * k, -1)))
    torch.testing.assert_close(big["train/score_rms"], k * v["train/score_rms"], rtol=1e-5, atol=0)
    torch.testing.assert_close(big["train/margin_top2"], k * v["train/margin_top2"], rtol=1e-5, atol=0)
    assert big["train/drop_entropy"] < 1e-3 and big["train/drop_pmax"] > 0.999
    assert big["train/slate_saturated_frac"] == 1.0, "inflated scores must saturate every slate"
    assert big["train/slate_tied_frac"] == v["train/slate_tied_frac"], \
        "tie rate is relative to the slate's own scale, so it must be scale-free"

    model, cfg, ids = make("original", B=4, L=48)              # real token_step shapes, E > 0
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    _, mem, sel_d, _, sel_scores = token_step(model, scorer, ids, return_scores=True)
    assert mem.E > 0 and sel_scores.shape == sel_d.shape == (mem.E, ids.size(0), cfg.mem_chunks + 1)
    t = scorer_telemetry(sel_scores, sel_d)
    assert t.shape == (len(SCORER_TELEMETRY_KEYS),) and torch.isfinite(t).all()
    print("scorer telemetry ok")


def test_detach_scorer_emb():
    """--detach-scorer-emb (2026-07-28): the SCORER's view of the token embeddings is severed, so
    the credit/read-STE can no longer rewrite the TIED vocabulary embedding through the scorer's
    INPUT, while the reader path is untouched. Values are identical (a detach changes no forward),
    the scorer's own parameters receive the SAME gradient, and an LM loss still trains model.tok."""
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import flush_recovery, token_step
    from needle_task.ssa_parallel import TokenScorer
    torch.manual_seed(0)
    model, cfg, ids = make("original", B=3, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)

    def run(detach):
        lg, mem, sel_d, _, sc = token_step(model, scorer, ids, return_scores=True,
                                           detach_scorer_emb=detach)
        assert mem.E > 0
        credit = -torch.log1p(-sel_d.clamp(max=1 - 1e-6)).mean()     # survival-credit surrogate
        g = torch.autograd.grad(credit, (model.tok.weight, scorer.head.weight),
                                allow_unused=True, retain_graph=True)
        lm = F.cross_entropy(lg[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
        return lg, mem, sc, g, torch.autograd.grad(lm, (model.tok.weight,), retain_graph=True)[0]

    lg0, m0, s0, (gt0, gh0), lm0 = run(False)
    lg1, m1, s1, (gt1, gh1), lm1 = run(True)
    assert torch.equal(m0.decisions, m1.decisions) and torch.equal(s0, s1) and torch.equal(lg0, lg1)
    assert gt0 is not None and gt0.abs().sum() > 0, "without the flag the leak must exist"
    assert gt1 is None or gt1.abs().sum() == 0, "credit must not reach the tied embedding"
    assert gh1.abs().sum() > 0, "the scorer's own parameters keep the credit signal"
    torch.testing.assert_close(gh1, gh0)              # only the INPUT path is cut, not the head's
    assert lm1.abs().sum() > 0, "the reader path must still train the tied embedding"
    assert not torch.allclose(lm1, lm0), "the read-STE's embedding path must be gone under the flag"

    # the deferred flush is the weight-64 credit path, so it carries the flag too
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -6:-1] = True
    base = dict(recovery_trigger=-1.0, recovery_max=0, recovery_frac=1.0, recovery_accept=1.0,
                search_rows=64, search_topk=0, search_first=0, search_spread=0, search_fallback=0,
                credit_step="both", grad_checkpoint=False, placebo_rows=0, accept_horizon=0)
    for detach, want in ((False, True), (True, False)):
        args = argparse.Namespace(**base, detach_scorer_emb=detach)
        L, *_, nr, _, _, _, _, _, _ = flush_recovery(
            model, scorer, [(ids, amask, [((0, 4),)] * ids.size(0))], args,
            cfg.chunk_size, ids.device, norm_n=ids.size(0))
        assert nr > 0, "the flush must accept something for the credit path to exist"
        g = torch.autograd.grad(L, (model.tok.weight, scorer.head.weight), allow_unused=True)
        assert (g[0] is not None and g[0].abs().sum() > 0) == want, \
            f"flush credit -> tok embeddings should be {want} at detach={detach}"
        assert g[1] is not None and g[1].abs().sum() > 0, "flush credit must always reach the scorer"
    print("detach-scorer-emb ok (scorer input severed, head grad identical, reader intact, flush wired)")


def test_split_opt():
    """--split-opt (2026-07-28): flag OFF is the legacy single AdamW over model+scorer(+heads) under
    ONE joint clip — a scorer-side spike then scales the reader's gradient down by the same factor
    (the pathology). Flag ON builds two optimizers over the same partition, clips each side at its
    own bound, and both step."""
    import argparse
    import itertools
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import build_optimizers, clip_gradients, parameter_norm
    from needle_task.ssa_parallel import TokenScorer
    torch.manual_seed(0)
    model, cfg, _ = make("original", B=2, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    mps, sps = list(model.parameters()), list(scorer.parameters())
    mk_args = lambda split, sc=None: argparse.Namespace(lr=1e-2, weight_decay=0.01,
                                                        split_opt=split, scorer_grad_clip=sc)

    def seed(reader_n, scorer_n):                          # grads everywhere, exact per-side norms
        for p in itertools.chain(mps, sps):
            p.grad = torch.ones_like(p)
        for ps, n in ((mps, reader_n), (sps, scorer_n)):
            k = n / parameter_norm(ps, True)
            for p in ps: p.grad.mul_(k)
    norms = lambda: (float(parameter_norm(mps, True)), float(parameter_norm(sps, True)))

    joint = build_optimizers(mk_args(False), model, scorer, None, False)
    assert len(joint) == 1 and sum(len(g["params"]) for g in joint[0].param_groups) == len(mps) + len(sps)
    seed(0.5, 100.0)
    gn, gn_s = clip_gradients(model, scorer, False, 1.0, 1.0)
    assert gn_s is None, "the joint path must clip once"
    torch.testing.assert_close(gn, torch.tensor(math.hypot(0.5, 100.0)), rtol=1e-4, atol=1e-4)
    r, s_ = norms()          # rtol 1e-4, not fp32-default: `seed` hits the requested per-side norms
    assert abs(r - 0.5 / float(gn)) < 1e-4 and abs(s_ - 100.0 / float(gn)) < 1e-4   # ONE factor
    # only to fp32 rounding and the norm's accumulation order differs by DEVICE (CUDA measured
    # 1.9e-6 relative vs the 1.3e-6 fp32 default -> stab2 preflight failed on RTX, 2026-07-28).
    # Every real failure here is order-of-magnitude: a wrong per-side clip gives 0.707 or 141.
    assert r < 0.01, "the joint clip crushes a healthy reader when the scorer spikes"

    split = build_optimizers(mk_args(True, 2.0), model, scorer, None, False)
    assert len(split) == 2 and len(split[0].param_groups[0]["params"]) == len(mps)
    assert len(split[1].param_groups[0]["params"]) == len(sps)
    seed(0.5, 100.0)
    gn, gn_s = clip_gradients(model, scorer, True, 1.0, 2.0)
    torch.testing.assert_close(gn, torch.tensor(0.5), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gn_s, torch.tensor(100.0), rtol=1e-4, atol=1e-4)
    r, s_ = norms()
    assert abs(r - 0.5) < 1e-4, "a reader under its own bound must be untouched by a scorer spike"
    assert abs(s_ - 2.0) < 1e-4, "the scorer side must clip at --scorer-grad-clip"
    before = [p.detach().clone() for p in itertools.chain(mps, sps)]
    for o in split: o.step()
    assert all(not torch.equal(a, b) for a, b in zip(before, itertools.chain(mps, sps))), \
        "both optimizers must step on the same schedule"
    print("split-opt ok (partition preserved, per-side clip budgets, both sides step)")


def test_score_norm():
    """--score-norm (2026-07-28): per-slate stop-grad standardization. Order-preserving, so the
    argmin policy and the whole membership are unchanged end-to-end; what changes is the effective
    temperature every softmax consumer sees. Detached stats mean d s~/d s is exactly 1/clamped-rms
    (no second-order term), and the sweep applies it too — visible through Boltzmann sampling,
    which becomes scale-free by design."""
    from dataclasses import replace
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import token_step
    from needle_task.ssa_parallel import SCORE_NORM_SIGMA, TokenScorer, standardize_scores
    torch.manual_seed(0)
    raw = torch.randn(6, 5, dtype=torch.float64) * 3
    raw[0] = torch.tensor([1.0, 1.0001, 0.9999, 2.0, 5.0])     # near-tie: margin << the slate's scale
    raw[1] = 4.0 + torch.tensor([0.0, 1e-3, -1e-3, 2e-3, -2e-3]) * 1e-3   # rms under the 0.05 floor
    raw[2] = raw[2] * 1e4                                      # rms over the 20.0 ceiling
    s = raw.clone().requires_grad_()
    sn = standardize_scores(s)
    rms = (raw - raw.mean(-1, keepdim=True)).square().mean(-1).sqrt()
    clamped = rms.clamp(*SCORE_NORM_SIGMA)
    assert float(sn.detach().mean(-1).abs().max()) < 1e-12, "each slate must be centered"
    torch.testing.assert_close(sn.detach().square().mean(-1).sqrt(), rms / clamped)
    assert (clamped != rms).sum() == 2, "the floor and the ceiling rows must both be clamped"
    assert torch.equal(raw.argmin(-1), sn.detach().argmin(-1)), "standardization must preserve order"
    g, = torch.autograd.grad(sn.sum(), s)
    torch.testing.assert_close(g, (1 / clamped)[:, None].expand_as(g))   # stats carry no gradient

    model, cfg, ids = make("original", B=4, L=48)               # end-to-end: same policy, new scale
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=32, layers=1)
    with torch.no_grad():                                      # inflate ||s||: the runaway being fixed
        scorer.head.weight.mul_(300.0)
    _, m0, d0, _, s0 = token_step(model, scorer, ids, return_scores=True)
    model.cfg = replace(cfg, score_norm=True)
    _, m1, d1, _, s1 = token_step(model, scorer, ids, return_scores=True)
    assert m0.E > 0 and torch.equal(m1.decisions, m0.decisions), "argmin is scale-free: same membership"
    torch.testing.assert_close(s1, standardize_scores(s0.detach()))   # ONE s~ for d/STE/credit/telemetry
    assert not torch.equal(d1, d0), "the softmax consumers must see a different temperature"
    assert float(d0.detach().max()) > 0.999 > float(d1.detach().max()), \
        "the inflated softmax must saturate where the standardized one does not"
    g, = torch.autograd.grad(s1.square().mean(), (scorer.head.weight,))
    assert g.abs().sum() > 0, "the credit path stays live through the normalization"
    torch.manual_seed(3); mb1 = token_step(model, scorer, ids, sample_temp=1.0)[1]
    model.cfg = cfg
    torch.manual_seed(3); mb0 = token_step(model, scorer, ids, sample_temp=1.0)[1]
    assert not torch.equal(mb0.decisions, mb1.decisions), \
        "the sweep must standardize too: sampling from the same seed becomes scale-free"
    print("score-norm ok (centered/clamped, order-preserving, no stat grad, sweep + step wired)")


def test_credit_occ_norm():
    """--credit-occ-norm (2026-07-28): the SURVIVAL push fires once per slate row C* sat in, so an
    event admitted at a long stage collected ~E times the credit of the same event at a short one.
    Dividing by the occurrence count |H_i| makes one verified event weigh the same at every stage.
    The PAIRWISE term is left alone — C* is evicted at most once per trajectory, so it already
    fires at most once."""
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from parallel_train import counterfactual_credit
    C, M = 4, 2
    slate = torch.tensor([1.0, -2.0, 0.5])                     # the SAME slate at every step, so the
                                                               # per-step push is constant and totals compare

    def run(E, occ_norm, step):
        cands = torch.tensor([[[0, 1, 2]]]).expand(1, E, M + 1).contiguous()   # C* = chunk 0 everywhere
        dec = torch.ones(1, E, dtype=torch.long); dec[0, -1] = 0   # C* is the recorded drop at the LAST step
        mem = Membership(torch.zeros(1, E, M, dtype=torch.long), torch.ones(E, M, dtype=torch.bool),
                         cands, torch.zeros(1, E, M, dtype=torch.long), dec)
        sc = slate.expand(E, 1, M + 1).clone().requires_grad_()
        args = argparse.Namespace(credit_step=step, credit_advantage="relative", ste_temp=1.0,
                                  credit_occ_norm=occ_norm)
        return counterfactual_credit(torch.softmax(-sc, -1), (cands * C).permute(1, 0, 2), sc, mem,
                                     [(0, 0, 0.5)], torch.tensor([1.0]), C, args)

    surv = {(E, f): run(E, f, "rerun") for E in (1, 4) for f in (False, True)}
    pair = {(E, f): run(E, f, "evict") for E in (1, 4) for f in (False, True)}
    assert min(float(surv[1, False].detach()), float(pair[1, False].detach())) > 0, "both terms live"
    torch.testing.assert_close(surv[4, False], 4 * surv[1, False])   # unnormalized: scales with |H_i|
    torch.testing.assert_close(surv[4, True], surv[1, False])        # normalized: one event, one unit
    torch.testing.assert_close(surv[1, True], surv[1, False])        # |H_i| == 1 is a no-op
    for k in ((1, True), (4, False), (4, True)):
        torch.testing.assert_close(pair[k], pair[1, False], msg=f"pairwise term moved at {k}")
    print("credit-occ-norm ok (survival divided by |H_i|, pairwise untouched)")


def test_stab_flags_cli_smoke():
    """1-epoch CPU end-to-end with ALL FOUR 2026-07-28 stabilizers on together (they are
    independent arms, so the composite must run): trains, evaluates, exits 0. Plus the guard that
    --scorer-grad-clip cannot be passed without --split-opt, where it would silently do nothing."""
    import subprocess
    root = Path(__file__).resolve().parent.parent
    base = [sys.executable, "experiments/token_train.py", "--task", "assoc_recall",
            "--num-pairs", "8", "--num-triggered", "2", "--key-length", "2", "--value-length", "2",
            "--pair-gap", "0:4", "--train-examples", "24", "--batch-size", "8", "--epochs", "1",
            "--device", "cpu", "--n-layers", "1", "--d-model", "32", "--n-heads", "4", "--d-ff", "64",
            "--chunk-size", "8", "--mem-chunks", "2", "--window-chunks", "1",
            "--scorer-dim", "16", "--scorer-layers", "1", "--dropout", "0",
            "--curriculum-evict", "--stage-gate", "0.8", "--stage-max-epochs", "40",
            "--wandb-mode", "disabled", "--locality-examples", "2", "--generation-examples", "2"]
    flags = ["--detach-scorer-emb", "--split-opt", "--score-norm", "--credit-occ-norm"]
    out = subprocess.run(base + flags, cwd=root, capture_output=True, text=True)
    assert out.returncode == 0, f"smoke failed:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}"
    assert "final_generation_exact" in out.stdout, "the run must reach the final generation eval"
    bad = subprocess.run(base + ["--scorer-grad-clip", "0.5"], cwd=root, capture_output=True, text=True)
    assert bad.returncode != 0 and "--scorer-grad-clip" in bad.stderr, \
        "a scorer clip without --split-opt must be refused, not silently ignored"
    print("stabilizer flags 1-epoch CPU smoke ok (all four together)")


def test_fixed_schedule_plan():
    """--stage-schedule fixed's plan arithmetic: every non-final stage gets exactly K epochs, the
    integer slack accrues to the final stage so it always clears --stage-tail, the plan spends the
    whole --epochs budget, a single-stage ladder is a no-op at any tail, and a budget too small for
    the ladder is REFUSED -- silently degenerating is what stranded 16/144 runs below target
    difficulty in the first place."""
    from needle_task.train import fixed_stage_plan
    assert fixed_stage_plan(3, 8, 2) == (3, [3, 3, 2])         # the CLI smoke's schedule
    assert fixed_stage_plan(2, 8, 2) == (6, [6, 2])
    assert fixed_stage_plan(5, 240, 40) == (50, [50, 50, 50, 50, 40])   # exact fit: no slack
    assert fixed_stage_plan(4, 200, 40) == (53, [53, 53, 53, 41])       # 1 slack epoch -> the tail
    assert fixed_stage_plan(2, 41, 40) == (1, [1, 40])         # tightest ladder that still fits
    assert fixed_stage_plan(1, 8, 40) == (0, [8])              # no ladder: K=0 no-op, tail moot
    for n_stages, epochs, tail in [(3, 40, 12), (4, 100, 25), (6, 200, 40), (2, 3, 1), (7, 61, 40)]:
        k, plan = fixed_stage_plan(n_stages, epochs, tail)
        assert len(plan) == n_stages and sum(plan) == epochs   # the whole budget, and no more
        assert set(plan[:-1]) == {k} and plan[-1] >= tail      # uniform K, tail guaranteed
        assert plan[-1] - tail < n_stages - 1                  # tail slack is only the remainder
    for bad in [(3, 41, 40), (5, 40, 40), (2, 40, 40), (4, 10, 40), (3, 100, 0)]:
        try:
            fixed_stage_plan(*bad)
        except ValueError:
            continue
        raise AssertionError(f"fixed_stage_plan{bad} must refuse the budget, not degenerate")
    print("fixed stage-schedule plan arithmetic ok")


def _stage_timeline(stdout: str) -> tuple[list[int], list[int]]:
    """(epochs at which a stage advanced, epochs trained per stage) from a trainer's stdout. Both
    trainers print their 'stage ->' line inside the advancing epoch, ahead of its summary line."""
    import re
    adv, last, pending = [], 0, 0
    for m in re.finditer(r"stage -> \d+|epoch=(\d+)", stdout):
        if m.group(1) is None:
            pending += 1
        else:
            last = int(m.group(1))
            adv += [last] * pending
            pending = 0
    return adv, [b - a for a, b in zip([0] + adv, adv + [last])]


def test_fixed_schedule_cli():
    """--stage-schedule fixed on BOTH arms (2026-07-28: gated advancement plus early
    stopping ended runs inside ONE benchmark cell at different difficulty stages after different
    token budgets, 16/144 never reaching target). On a 3-rung copy ladder with --epochs 8
    --stage-tail 2 the SSA-semi and transformer arms must get the IDENTICAL schedule -- advance at
    epochs 3 and 6, [3, 3, 2] epochs per stage, >= tail at the final rung -- although --stage-gate
    0.0 passes every epoch and --stop-at-exact 0.0001 is met well before the budget ends. The gated
    control run proves both counterfactuals are live and that the default path is untouched: the
    same config advances at epochs 1 and 2 and then stops early. (--payload-vocab-size 1 makes the
    copy answer a constant, so val/exact reaches 1.0 deterministically in a few CPU epochs.)"""
    import subprocess
    root = Path(__file__).resolve().parent.parent
    task = ["--task", "copy", "--context-length", "34", "--num-needles", "1", "--needle-length", "2",
            "--payload-vocab-size", "1", "--train-examples", "24", "--batch-size", "8",
            "--device", "cpu", "--n-layers", "1", "--d-model", "32", "--n-heads", "4", "--d-ff", "64",
            "--chunk-size", "8", "--mem-chunks", "2", "--window-chunks", "1", "--dropout", "0",
            "--curriculum-evict", "--epochs", "8", "--stage-gate", "0.0",
            "--stop-at-exact", "0.0001", "--stop-patience", "1", "--wandb-mode", "disabled",
            "--locality-examples", "2", "--generation-examples", "2"]
    arms = {"ssa_semi": [sys.executable, "experiments/token_train.py",
                         "--scorer-dim", "16", "--scorer-layers", "1"],
            "transformer": [sys.executable, "-m", "needle_task.train", "--no-progress"]}
    for name, arm in arms.items():
        def run(extra):
            out = subprocess.run(arm + task + extra, cwd=root, capture_output=True, text=True)
            assert out.returncode == 0, \
                f"{name} {extra} failed:\n{out.stdout[-2000:]}\n{out.stderr[-3000:]}"
            return out.stdout
        fixed = run(["--stage-schedule", "fixed", "--stage-tail", "2"])
        assert "curriculum stages: [18, 26, 34]" in fixed, f"{name}: the 3-rung ladder must print"
        assert "fixed stage schedule: K=3 epochs per non-final stage, plan=[3, 3, 2]" in fixed, \
            f"{name} must log the computed plan once at startup"
        assert "--stop-at-exact ignored" in fixed, f"{name} must announce the disabled early stop"
        adv, per_stage = _stage_timeline(fixed)
        assert adv == [3, 6], f"{name} advanced at {adv}: the gate, not the K=3 schedule, moved it"
        assert per_stage == [3, 3, 2], f"{name} spent {per_stage} epochs per stage, not the plan"
        assert per_stage[-1] >= 2, f"{name} shorted the --stage-tail budget at the final stage"
        assert "early stop" not in fixed, f"{name} must spend the whole budget under fixed"
        assert fixed.count("[SCHEDULED]") == 2 and "[gate passed]" not in fixed
        gated = run([])                                        # the default path: unchanged behavior
        assert _stage_timeline(gated)[0] == [1, 2], f"{name} gated must advance as soon as it earns it"
        assert "early stop at epoch" in gated, f"{name} gated must still honor --stop-at-exact"
        assert "[SCHEDULED]" not in gated and "fixed stage schedule" not in gated
    print("fixed stage-schedule CLI smoke ok (both arms scheduled alike; gated path unchanged)")




def test_seg_bias_flag():
    """--no-seg-bias ablation: with model.seg zeroed the two settings are bit-identical (the
    bias is exactly q.seg[slot]); with seg nonzero they differ; flag off leaves seg gradient-free.
    Runs both the flex-off gather path and (on CUDA) the flex path."""
    import dataclasses
    from needle_task.ssa_parallel import forward_parallel, replay, decide_recency, n_chunks
    torch.manual_seed(3)
    model, cfg, ids = make("original", torch.float64, B=2, L=40)
    T = n_chunks(ids.size(1), cfg.chunk_size)
    mem = replay(ids.size(0), T, cfg, ids.device, decide_recency(cfg.chunk_size))
    off = dataclasses.replace(cfg, seg_bias=False)
    with torch.no_grad():
        model.seg.zero_()
        a = forward_parallel(model, ids, mem, use_flex=False)
        model.cfg = off
        b = forward_parallel(model, ids, mem, use_flex=False)
        assert torch.equal(a, b), "seg==0: flag must be a bit-exact no-op"
        model.cfg = cfg
        model.seg.normal_(0, 0.5)
        c = forward_parallel(model, ids, mem, use_flex=False)
        model.cfg = off
        d = forward_parallel(model, ids, mem, use_flex=False)
    assert not torch.allclose(a, c), "nonzero seg must change the biased forward"
    assert torch.equal(b, d), "flag off must ignore seg entirely"
    model.cfg = off
    loss = forward_parallel(model, ids, mem, use_flex=False).sum()
    loss.backward()
    assert model.seg.grad is None or torch.all(model.seg.grad == 0), "flag off: no seg gradient"
    if torch.cuda.is_available():
        # flex needs head_dim >= 16: a fresh fp32 model at d_model 64 / 4 heads (Dh 16),
        # the same larger-config convention the other flex tests use
        torch.manual_seed(3)
        cfg2 = SSAConfig(vocab_size=16, pad_id=0, max_seq_len=64, n_layers=2, d_model=64,
                         n_heads=4, d_ff=128, dropout=0.0, chunk_size=4, mem_chunks=4,
                         window_chunks=2, position_mode="original")
        m2 = SSAModel(cfg2).cuda()
        ids2 = torch.randint(1, cfg2.vocab_size, (2, 40), device="cuda")
        T2 = n_chunks(ids2.size(1), cfg2.chunk_size)
        mem2 = replay(ids2.size(0), T2, cfg2, ids2.device, decide_recency(cfg2.chunk_size))
        off2 = dataclasses.replace(cfg2, seg_bias=False)
        with torch.no_grad():
            m2.seg.normal_(0, 0.5)
            f_on = forward_parallel(m2, ids2, mem2, use_flex=True)
            g_on = forward_parallel(m2, ids2, mem2, use_flex=False)
            m2.cfg = off2
            f_off = forward_parallel(m2, ids2, mem2, use_flex=True)
            g_off = forward_parallel(m2, ids2, mem2, use_flex=False)
        torch.testing.assert_close(f_off, g_off, atol=3e-4, rtol=3e-4)
        torch.testing.assert_close(f_on, g_on, atol=3e-4, rtol=3e-4)
        assert not torch.allclose(f_on, f_off), "flex path must honor the flag"
        print("seg-bias flag ok (gather + flex)")
    else:
        print("seg-bias flag ok (gather; flex skipped, CUDA unavailable)")


def test_anneal_limits():
    """The annealed soft read's two endpoints and its gradient route, fp64.
    (a) lambda=0 -> forward_annealed IS full causal attention: it matches a dense causal reference
        built independently here from the same weights (no memory, no mask, no slot bias).
    (b) lambda=1, tau=1e-4 on a greedy sweep -> it reproduces forward_parallel's HARD read. This is
        what PINS the t_e alignment: decision step e must bias query chunks t >= w+M+1+e, and any
        off-by-one leaves a chunk's ghost visible (or kills a live resident) for one whole chunk.
    (c) the scorer's read-path gradient exists ONLY through omega — nonzero at 0<lambda<1, exactly
        zero at lambda=0, with the scorer's input path detached so omega is the only route."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import anneal_logw
    from needle_task.ssa import apply_rope, rope_tables
    from needle_task.ssa_parallel import TokenScorer, batched_scorer, forward_annealed, frozen_features

    def dense_causal(model, ids):                              # independent reference: a plain causal
        cfg = model.cfg; B, L = ids.shape                      # transformer over the model's own blocks
        H, Dh = cfg.n_heads, cfg.d_model // cfg.n_heads
        cos, sin = rope_tables(torch.arange(L)[None], Dh, cfg.rope_theta, torch.float64)
        fut = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
        x = model.tok(ids)
        for blk in model.blocks:
            q, k, v = blk.attn.qkv(blk.n1(x)).view(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4)
            q, k = apply_rope(q, cos[:, None], sin[:, None]), apply_rope(k, cos[:, None], sin[:, None])
            a = ((q @ k.transpose(-1, -2)) / Dh ** 0.5).masked_fill(fut, float("-inf")).softmax(-1)
            x = x + blk.attn.out((a @ v).transpose(1, 2).reshape(B, L, cfg.d_model))
            x = x + blk.ffn(blk.n2(x))
        return F.linear(model.norm(x), model.tok.weight)

    torch.manual_seed(0)
    model, cfg, ids = make("original", torch.float64, B=3, L=48)
    model.scorer = torch.nn.Identity()
    scorer = TokenScorer(cfg, dim=16, layers=1).to(torch.float64)
    B, T = ids.size(0), n_chunks(ids.size(1), cfg.chunk_size)
    torch.testing.assert_close(forward_annealed(model, ids, torch.zeros(B, T, T, dtype=torch.float64)),
                               dense_causal(model, ids), atol=1e-9, rtol=1e-9)

    feats = frozen_features(model, ids, "tokens").detach()
    mem = sweep_decisions(scorer, feats, T, cfg)               # greedy bookkeeping, exactly as training
    assert mem.E > 0, "the limit test needs evictions to have happened"
    scores = batched_scorer(scorer, feats, mem, cfg)
    logw = anneal_logw(scores, mem, cfg, T, 1.0, 1e-4)
    soft = forward_annealed(model, ids, logw)
    torch.testing.assert_close(soft, forward_parallel(model, ids, mem, use_flex=False),
                               atol=1e-4, rtol=1e-4)           # seg is at its zero init here
    with torch.no_grad():
        model.seg.normal_(0, 0.5)
    assert torch.equal(forward_annealed(model, ids, logw), soft), \
        "the annealed read must never consult model.seg — a ghost has no slot to index it by"
    with torch.no_grad():
        model.seg.zero_()

    for lam, want in ((0.5, True), (0.0, False)):
        lw = anneal_logw(batched_scorer(scorer, feats, mem, cfg), mem, cfg, T, lam, 0.5)
        g = torch.autograd.grad(forward_annealed(model, ids, lw).square().mean(),
                                scorer.head.weight, allow_unused=True)[0]
        got = g is not None and bool(g.abs().sum() > 0)
        assert got == want, f"lambda={lam}: scorer read-path gradient present={got}, expected {want}"
    # (d) NaN regression (the 2026-08-01 pilot crash): lam=1.0 exactly + a saturated slate
    # (p=1.0 in fp32) must give finite loss AND finite scorer gradients — the argument cap, not
    # the output clamp, is what protects the backward (0 * inf = NaN through clamp_min).
    from token_train import anneal_logw
    sat = torch.zeros(1, mem.E, cfg.mem_chunks + 1)
    sat[..., 0] = -60.0                                       # huge margin: softmax saturates to 1.0
    sat = sat.requires_grad_(True)
    lw = anneal_logw(sat, mem.rows(slice(0, 1)), cfg, T, 1.0, 0.05)
    assert torch.isfinite(lw).all(), "logw must be finite at lam=1 with saturated slates"
    lw.sum().backward()
    assert torch.isfinite(sat.grad).all(), "backward must be finite at the saturation boundary"
    # (e) gain scales the bias linearly and leaves unbiased chunks at exactly zero
    s2 = torch.randn(1, mem.E, cfg.mem_chunks + 1)
    g1 = anneal_logw(s2, mem.rows(slice(0, 1)), cfg, T, 0.7, 0.5)
    g4 = anneal_logw(s2, mem.rows(slice(0, 1)), cfg, T, 0.7, 0.5, gain=4.0)
    torch.testing.assert_close(g4, (g1 * 4).clamp_min(-100.0))
    assert (g4[g1 == 0] == 0).all(), "gain must not perturb unbiased (log w = 0) chunks"
    # (f) --anneal-support: below the scheduled threshold a chunk is EXACTLY absent (finfo.min,
    # which no content logit can beat — unlike the gain's finite handicap), log w == 0 is exempt,
    # and the (1, 0+) endpoint still reproduces the hard read. More exactly, in fact: support also
    # removes the omega = 1e-6 ghost leak the clamp leaves behind.
    thr = math.log(0.5)
    sup = anneal_logw(scores, mem, cfg, T, 1.0, 1e-4, support=thr)
    below, mv = (logw < thr) & (logw != 0), torch.finfo(logw.dtype).min
    assert bool(below.any()) and bool((logw == 0).any()), "case (f) needs masked AND exempt entries"
    assert bool((sup[below] == mv).all()), "below-threshold log w must be the mask value exactly"
    assert torch.equal(sup[logw == 0], logw[logw == 0]), "log w == 0 (window/self/pre-slate) is never masked"
    assert torch.equal(sup[~below], logw[~below]), "support must leave the contested band untouched"
    torch.testing.assert_close(forward_annealed(model, ids, sup),
                               forward_parallel(model, ids, mem, use_flex=False), atol=1e-4, rtol=1e-4)
    # (h) --anneal-support-mode step (the alias3 fix, 2026-08-02): the cumulative form thresholds
    # ACCUMULATED log w, taxing a resident for the length of its residency — k modest factors sum
    # below any fixed threshold — while deployment kills a chunk by ONE decisive argmin. Step mode
    # thresholds each chunk's WORST single slate factor instead: under uniform hazard (p = 1/(M+1)
    # every step, no step decisive) it must mask NOTHING where cumulative masks every long-lived
    # chunk; one decisive step must mask exactly its victim; mid-ramp lam p <= lam < 1 - prog/2
    # can mask nothing; and the (1, 0+) endpoint must still reproduce the hard read.
    uni = torch.zeros(B, mem.E, cfg.mem_chunks + 1, dtype=torch.float64)
    k_star = math.ceil(thr / math.log1p(-1.0 / (cfg.mem_chunks + 1)))
    counts = torch.zeros(B, T).scatter_add_(1, mem.cands.flatten(1),
                                            torch.ones(B, mem.E * (cfg.mem_chunks + 1)))
    assert counts.max() >= k_star, f"case (h) needs a chunk with >= {k_star} slate appearances"
    lw_u = anneal_logw(uni, mem, cfg, T, 1.0, 1.0)
    cum_u = anneal_logw(uni, mem, cfg, T, 1.0, 1.0, support=thr)
    stp_u = anneal_logw(uni, mem, cfg, T, 1.0, 1.0, support=thr, support_step=True)
    assert bool((cum_u == mv).any()), "cumulative must mask the long-lived chunks under uniform hazard"
    assert torch.equal(stp_u, lw_u), "no single step is decisive: step mode must mask nothing"
    dec = uni.clone(); dec[:, 0, 0] = -60.0                   # one decisive drop at step 0
    stp_d = anneal_logw(dec, mem, cfg, T, 1.0, 1e-4, support=thr, support_step=True)
    for b in range(B):
        masked = (stp_d[b] == torch.finfo(stp_d.dtype).min).any(0).nonzero().flatten()
        assert masked.tolist() == [int(mem.cands[b, 0, 0])], \
            "step mode must mask exactly the decisively dropped chunk"
    half = anneal_logw(scores, mem, cfg, T, 0.5, 1e-4, support=math.log(0.25), support_step=True)
    assert not bool((half == mv).any()), "mid-ramp: lam p <= 0.5 < 0.75, nothing is decisive yet"
    sup_s = anneal_logw(scores, mem, cfg, T, 1.0, 1e-4, support=thr, support_step=True)
    torch.testing.assert_close(forward_annealed(model, ids, sup_s),
                               forward_parallel(model, ids, mem, use_flex=False), atol=1e-4, rtol=1e-4)
    # (g) the mass -> scorer channel (--anneal-distill-weight). The teacher must be computed under
    # the ANNEALED read (mass changes when the bias is applied), carry no gradient, and its argmax
    # must be pushed UP against its slate-mates by the listwise KL. Weight 0 injects nothing.
    from token_train import anneal_distill_loss, annealed_attention_mass
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -5:] = True
    mass = annealed_attention_mass(model, ids, amask, logw)
    assert mass.shape == (B, T) and not mass.requires_grad and mass.grad_fn is None, \
        "the mass teacher is the no_grad side of the distillation"
    first = int((ids.size(1) - 5 - 1) // cfg.chunk_size)       # chunk of the first prediction row
    assert bool((mass[:, first:] == 0).all()) and bool((mass[:, :first] > 0).all()), \
        "mass must be zeroed at/after the first prediction-row chunk and live before it"
    assert not torch.allclose(mass, annealed_attention_mass(model, ids, amask, torch.zeros_like(logw))), \
        "the recomputed row scores must carry the log-omega bias of the read being trained under"

    star = mem.cands[:, 0, 0]                                  # the known argmax chunk, per row
    syn = torch.full((B, T), 1e-3, dtype=logw.dtype); syn[torch.arange(B), star] = 1.0
    hit = mem.cands == star[:, None, None]                     # [B, E, M+1]

    def slate_margin():                                        # star's score minus its slate-mates'
        with torch.no_grad():
            s = batched_scorer(scorer, feats, mem, cfg)
            gap = (s * hit).sum(-1) - (s * ~hit).sum(-1) / (~hit).sum(-1)
            return float((gap * hit.any(-1)).sum() / hit.any(-1).sum())

    before, opt = slate_margin(), torch.optim.Adam(scorer.parameters(), lr=0.05)
    for _ in range(20):
        kl = anneal_distill_loss(batched_scorer(scorer, feats, mem, cfg), mem, syn, 1.0)
        opt.zero_grad(); kl.backward(); opt.step()
    assert slate_margin() > before, \
        f"the distillation must raise the mass argmax against its slate-mates ({before} -> {slate_margin()})"
    kl0 = 0.0 * anneal_distill_loss(batched_scorer(scorer, feats, mem, cfg), mem, mass, 1.0)
    assert float(kl0.detach()) == 0.0 and float(torch.autograd.grad(kl0, scorer.head.weight)[0].abs().sum()) == 0.0, \
        "weight 0 must be the feature OFF, not a scaled teacher"
    print(f"anneal limits ok (E={mem.E}, T={T}: lambda=0 is causal attention, "
          f"(1, 1e-4) is the hard read, omega is the only scorer read path, support masks "
          f"{int(below.sum())} entries exactly, step mode spares the {int(counts.max())}-slate "
          f"resident cumulative kills, mass margin {before:+.3f} -> {slate_margin():+.3f})")


def test_anneal_dense_head():
    """--anneal-head-weight (the dense teacher, mass primary): the
    ghost set matches the anneal_omega_stats convention at the answer chunk; a mass teacher
    concentrated on one ghost per row pulls the query head's top ghost to it; the trigger BCE
    target is the ghost-mass share (soft, in [0,1]); and gradients reach ONLY the heads —
    never the model or the eviction scorer (passenger principle)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import anneal_head_losses
    from needle_task.retrieval import RetrievalHeads, summary_vectors
    from needle_task.ssa_parallel import TokenScorer, frozen_features

    torch.manual_seed(0)
    model, cfg, ids = make("original")                        # C=4, M=4, w=2 -> T=12
    B, T, C, w = ids.size(0), n_chunks(ids.size(1), cfg.chunk_size), cfg.chunk_size, cfg.window_chunks
    scorer = TokenScorer(cfg, dim=16, layers=1)
    feats = frozen_features(model, ids, "tokens")
    mem = sweep_decisions(scorer, feats, T, cfg)
    heads = RetrievalHeads(cfg.d_model, 16, d_r=16)
    store = heads.summaries(summary_vectors("cls", scorer, feats, None))
    h = torch.randn(B, T, C, cfg.d_model, requires_grad=True)
    amask = torch.zeros(B, T * C, dtype=torch.bool); amask[:, -6:] = True
    rep = heads.condition(store, mem.residents[:, -1], mem.valid[-1],
                          heads.rep(h, amask, torch.rand(B, T * C), k=4))

    kstar = (T * C - 6 - 1) // C                              # first predicting row's chunk
    res = torch.zeros(B, T, dtype=torch.bool)
    for b in range(B):                                        # independent ghost derivation
        res[b, mem.residents[b, kstar][mem.valid[kstar]]] = True
    want_ghost = (torch.arange(T)[None] < kstar - w) & ~res

    mass = torch.full((B, T), 1e-4)                           # a whisper everywhere, a shout on
    star = torch.stack([want_ghost[b].nonzero().flatten()[0] for b in range(B)])
    mass[torch.arange(B), star] = 1.0                         # one chosen ghost per row
    mass[:, kstar:] = 0.0                                     # the mass convention: nothing at/after

    kl, bce, ghost = anneal_head_losses(heads, store, rep, mass, mem, amask, C, w, temp=1.0)
    assert torch.equal(ghost, want_ghost), "ghost set must match the omega-stats convention"
    assert torch.isfinite(kl) and torch.isfinite(bce) and kl > 0
    (kl + bce).backward()
    assert h.grad is None and model.tok.weight.grad is None, "dense head loss must not touch the model"
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in scorer.parameters()), \
        "dense head loss must not touch the eviction scorer (passenger principle)"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in heads.parameters())

    opt = torch.optim.Adam(heads.parameters(), lr=0.03)
    for _ in range(40):                                       # store/rep rebuilt per step, as the
        store_i = heads.summaries(summary_vectors("cls", scorer, feats, None))   # training loop does
        rep_i = heads.condition(store_i, mem.residents[:, -1], mem.valid[-1],
                                heads.rep(h.detach(), amask, torch.rand(B, T * C), k=4))
        kl, bce, _ = anneal_head_losses(heads, store_i, rep_i, mass, mem, amask, C, w, temp=1.0)
        opt.zero_grad(); (kl + bce).backward(); opt.step()
    with torch.no_grad():
        sc = heads.scores(store_i, rep_i)
    hit = (sc.masked_fill(~ghost, -1e9).argmax(-1) == star).float().mean()
    assert hit >= 0.5, f"the head must learn the mass teacher's top ghost (hit {hit:.2f})"
    # v31 (the APEX head arch): the trigger takes [rep ; 2 store margins] — the bare rep is 2 short,
    # which crashed every anneal_dhead run at its first soft batch.
    heads31 = RetrievalHeads(cfg.d_model, 16, d_r=16, arch="v31")
    store31 = heads31.summaries(summary_vectors("cls", scorer, feats, None))
    rep31 = heads31.condition(store31, mem.residents[:, -1], mem.valid[-1],
                              heads31.rep(h.detach(), amask, torch.rand(B, T * C), k=4))
    kl31, bce31, _ = anneal_head_losses(heads31, store31, rep31, mass, mem, amask, C, w, temp=1.0)
    assert torch.isfinite(kl31) and torch.isfinite(bce31), "v31 dense head losses must be finite"
    (kl31 + bce31).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in heads31.parameters())
    print(f"anneal dense head ok (ghost set exact, heads-only grads, top-ghost hit {hit:.2f}, "
          f"v31 margins wired)")


def test_head_input_norm():
    """--head-input-norm (2026-08-03): unit-RMS the hidden states the retrieval heads consume.
    The heads read the PRE-final-norm residual stream, whose scale grows with depth and drifts
    by position (a candidate cause of near-chance head skill), so this arm
    gives them a scale-stable view. Pins four things:
      (a) the normalized hiddens have RMS 1 per token vector, and the raw ones do not;
      (b) the query representation the heads score with actually CHANGES (the arm does work);
      (c) the STORE is untouched under --summary-source cls (the default every suite runs):
          it is built from token embeddings via chunk_cls, NOT from h — so this arm moves the
          query side only, and a reader must not credit it with a store fix;
      (d) the model's own logits and the membership are identical — head-side only."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from token_train import token_step
    from needle_task.retrieval import RetrievalHeads, failure_inputs, summary_vectors
    from needle_task.ssa_parallel import TokenScorer

    torch.manual_seed(0)
    model, cfg, ids = make("original")
    scorer = TokenScorer(cfg, dim=16, layers=1)
    heads = RetrievalHeads(cfg.d_model, 16, d_r=16)
    B = ids.size(0)
    amask = torch.zeros_like(ids, dtype=torch.bool); amask[:, -6:] = True

    logits, mem, _, _, feats_r, h_r = token_step(model, scorer, ids, want_h=True)
    norm = lambda h: h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6) * h.size(-1) ** 0.5
    h_n = norm(h_r)                                            # exactly token_train's expression

    rms = lambda h: h.pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms(h_n), torch.ones_like(rms(h_n)), atol=1e-5, rtol=1e-5)
    assert not torch.allclose(rms(h_r), torch.ones_like(rms(h_r)), atol=1e-2), \
        "the raw pre-norm residual must NOT already be unit-RMS, or the arm is a no-op"

    pm, tl = failure_inputs(logits.detach(), ids, amask)
    store_raw = heads.summaries(summary_vectors("cls", scorer, feats_r, h_r))
    store_nrm = heads.summaries(summary_vectors("cls", scorer, feats_r, h_n))
    assert torch.equal(store_raw, store_nrm), \
        "under --summary-source cls the store reads token embeddings, not h: it must be identical"

    rep_raw = heads.condition(store_raw, mem.residents[:, -1], mem.valid[-1], heads.rep(h_r, pm, tl))
    rep_nrm = heads.condition(store_nrm, mem.residents[:, -1], mem.valid[-1], heads.rep(h_n, pm, tl))
    assert not torch.allclose(rep_raw, rep_nrm, atol=1e-4), "the arm must change the query rep"
    assert torch.isfinite(rep_nrm).all()
    with torch.no_grad():
        d_scores = (heads.scores(store_nrm, rep_nrm) - heads.scores(store_raw, rep_raw)).abs().max()
    assert float(d_scores) > 1e-4, "normalizing the head input must move the head's ranking scores"

    logits2, mem2, _, _ = token_step(model, scorer, ids)        # head-side only: nothing upstream moves
    torch.testing.assert_close(logits, logits2, atol=1e-6, rtol=1e-6)
    assert torch.equal(mem.residents, mem2.residents) and torch.equal(mem.decisions, mem2.decisions)
    print(f"head input norm ok (RMS 1.0 exact, store untouched under cls, rep moves, "
          f"head scores shift {float(d_scores):.3f})")


def test_oracle_generation_wiring():
    """--oracle-membership generation (wired 2026-08-03): evaluate_generation(oracle=True) must
    build membership from each item's needle_spans and never consult the learned mask_fn — the
    gap that made every aliasdiag oracle row read generation_exact ~0 (the scorer those runs
    never trained) while their teacher-forced oracle eval read 0.9+."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from parallel_train import evaluate_generation
    from needle_task.config import DataConfig
    from needle_task.data import CharTokenizer, NeedleDataset
    dcfg = DataConfig(task="assoc_recall", haystack="filler", train_examples=8,
                      num_pairs=4, num_triggered=2, key_length=2, value_length=2,
                      pair_gap=(0, 4), seed=3)
    tok = CharTokenizer(dcfg)
    cfg = SSAConfig(vocab_size=len(tok.itos), pad_id=tok.pad_id, max_seq_len=256, n_layers=1,
                    d_model=32, n_heads=4, d_ff=64, dropout=0.0, chunk_size=4, mem_chunks=2,
                    window_chunks=1)
    torch.manual_seed(0)
    model = SSAModel(cfg)

    def no_mask(_):
        raise AssertionError("oracle generation must not consult the scorer mask")

    g = evaluate_generation(model, NeedleDataset(dcfg, "val", tok), tok, "cpu", 6, no_mask,
                            oracle=True)
    assert 0.0 <= g <= 1.0
    print(f"oracle generation wiring ok (gen={g:.3f} on an untrained reader, mask_fn untouched)")


def test_anneal_cli_smoke():
    """--anneal-frac 0.5 end to end on CPU: 4 epochs, the SOFT read for 1-2 and the existing hard
    path for 3-4. The schedule must be announced, lambda/tau/soft_exact logged for exactly the soft
    epochs, recovery off during them and BACK ON at the switch, and the run must finish. Plus the
    guard that the anneal cannot be stacked on --oracle-warmup, which owns the same epochs."""
    import re
    import subprocess
    root = Path(__file__).resolve().parent.parent
    base = [sys.executable, "experiments/token_train.py", "--task", "assoc_recall",
            "--num-pairs", "8", "--num-triggered", "2", "--key-length", "2", "--value-length", "2",
            "--pair-gap", "0:4", "--train-examples", "24", "--batch-size", "8", "--epochs", "4",
            "--device", "cpu", "--n-layers", "1", "--d-model", "32", "--n-heads", "4", "--d-ff", "64",
            "--chunk-size", "8", "--mem-chunks", "2", "--window-chunks", "1",
            "--scorer-dim", "16", "--scorer-layers", "1", "--dropout", "0",
            "--curriculum-evict", "--stage-gate", "0.8", "--stage-max-epochs", "40",
            "--wandb-mode", "disabled", "--locality-examples", "2", "--generation-examples", "2"]
    out = subprocess.run(base + ["--anneal-frac", "0.5", "--anneal-soft-eval"],
                         cwd=root, capture_output=True, text=True)
    assert out.returncode == 0, f"anneal smoke failed:\n{out.stdout[-2000:]}\n{out.stderr[-3000:]}"
    assert "annealed warmup: epochs 1..2 of 4" in out.stdout, "the schedule must be announced once"
    assert re.findall(r"anneal_lambda=([\d.]+)", out.stdout) == ["0.500", "1.000"], \
        "lambda must ramp linearly to 1 over the soft epochs, and be logged only there"
    assert out.stdout.count("soft_exact=") == 2, "soft_exact is a soft-phase-only metric"
    assert out.stdout.count("soft_token_acc=") == out.stdout.count("soft_loss=") == 2
    off = subprocess.run(base + ["--anneal-frac", "0.5"], cwd=root, capture_output=True, text=True)
    assert off.returncode == 0 and "soft_exact=" not in off.stdout, \
        "--anneal-soft-eval off must skip the second eval pass"
    assert re.findall(r"epoch=(\d+) rec=(on |off)", out.stdout) == \
        [("1", "off"), ("2", "off"), ("3", "on "), ("4", "on ")], "recovery must resume at the switch"
    assert "final_generation_exact" in out.stdout, "the run must reach the final generation eval"
    bad = subprocess.run(base + ["--anneal-frac", "0.5", "--oracle-warmup"],
                         cwd=root, capture_output=True, text=True)
    assert bad.returncode != 0 and "--anneal-frac" in bad.stderr, \
        "anneal + oracle-warmup must be refused, not silently resolved"
    ds = subprocess.run(base + ["--anneal-frac", "0.5", "--anneal-distill-weight", "1.0",
                                "--anneal-support"], cwd=root, capture_output=True, text=True)
    assert ds.returncode == 0, f"distill+support smoke failed:\n{ds.stdout[-2000:]}\n{ds.stderr[-3000:]}"
    assert "support -100->-0.693" in ds.stdout and "mass distill w=1" in ds.stdout, \
        "the soft phase must announce the support ramp and the mass teacher"
    assert ds.stdout.count("distill_kl=") == 2, "anneal_distill_kl is a soft-phase-only metric"
    assert all(float(v) > 0 for v in re.findall(r"distill_kl=([\d.]+)", ds.stdout)), \
        "a zero KL would mean the mass teacher never reached the slates"
    off2 = subprocess.run(base + ["--anneal-distill-weight", "1.0"], cwd=root,
                          capture_output=True, text=True)
    assert off2.returncode != 0 and "--anneal-distill-weight" in off2.stderr, \
        "the mass teacher without a soft phase is a silent no-op and must be refused"
    stp = subprocess.run(base + ["--anneal-frac", "0.5", "--anneal-distill-weight", "1.0",
                                 "--anneal-support", "--anneal-support-mode", "step"],
                         cwd=root, capture_output=True, text=True)
    assert stp.returncode == 0, f"step-support smoke failed:\n{stp.stdout[-2000:]}\n{stp.stderr[-3000:]}"
    assert "support[step]" in stp.stdout, "the soft phase must announce the step-mode threshold"
    dh = subprocess.run(base + ["--anneal-frac", "0.5", "--anneal-distill-weight", "1.0",
                                "--anneal-head-weight", "1.0", "--retrieve",
                                "--recovery-defer", "8", "--no-curriculum-evict"],
                        cwd=root, capture_output=True, text=True)
    # ^ no curriculum: stage 0 fits memory+window, so ghosts barely exist there and the head
    # KL is legitimately ~0; full-length training guarantees a live ghost set to assert on
    assert dh.returncode == 0, f"dense-head smoke failed:\n{dh.stdout[-2000:]}\n{dh.stderr[-3000:]}"
    assert "dense head teacher w=1" in dh.stdout, "the soft phase must announce the head teacher"
    assert dh.stdout.count("head_kl=") == 2 and "ac_agree=" in dh.stdout, \
        "head KL and the A_c agreement log are soft-phase-only metrics"
    assert all(float(v) > 0 for v in re.findall(r"head_kl=([\d.]+)", dh.stdout)), \
        "a zero head KL means the dense teacher never reached the ghosts"
    assert re.findall(r"anneal_tau=([\d.]+)", out.stdout)[-1] == "0.0500", \
        "the final soft epoch must reach --anneal-tau-min exactly (the (epoch-1)/S off-by-one)"
    badh = subprocess.run(base + ["--anneal-frac", "0.5", "--anneal-head-weight", "1.0"],
                          cwd=root, capture_output=True, text=True)
    assert badh.returncode != 0 and "--anneal-head-weight" in badh.stderr, \
        "the dense head teacher without --retrieve has no heads to train and must be refused"
    hn = subprocess.run(base + ["--anneal-frac", "0.5", "--anneal-distill-weight", "1.0",
                                "--anneal-head-weight", "1.0", "--retrieve",
                                "--recovery-defer", "8", "--no-curriculum-evict",
                                "--head-input-norm"],
                        cwd=root, capture_output=True, text=True)
    assert hn.returncode == 0, f"head-input-norm smoke failed:\n{hn.stdout[-2000:]}\n{hn.stderr[-3000:]}"
    assert all(float(v) > 0 for v in re.findall(r"head_kl=([\d.]+)", hn.stdout)), \
        "the dense teacher must still reach the ghosts under the normalized head input"
    badmode = subprocess.run(base + ["--anneal-frac", "0.5", "--anneal-support-mode", "step"],
                             cwd=root, capture_output=True, text=True)
    assert badmode.returncode != 0 and "--anneal-support-mode" in badmode.stderr, \
        "a support MODE without --anneal-support is a silent no-op and must be refused"
    print("anneal CLI smoke ok (2 soft epochs logged, hard path + recovery resume at the switch, "
          "mass distillation + support run and log, step-mode support announced and guarded)")


if __name__ == "__main__":
    for mode in ("original", "reindex"):
        test_fixed_mask_forward(mode)
        test_fixed_mask_forward(mode, dtype=torch.float64)
        test_query_tiled_attention(mode)
        test_convergence(mode)
        test_gradient_equivalence(mode)
        test_oracle_and_recency(mode)
    test_generation_mask_reuse()
    test_anneal_dense_head()
    test_head_input_norm()
    test_oracle_generation_wiring()
    test_oracle_forward_matches_sequential()
    test_mask_edit_search()
    test_multi_positive_split()
    test_sampled_action_pairwise_credit()
    test_scorer_gradient_diagnostics()
    test_shared_transformer_components()
    test_frozen_membership()
    test_frozen_ste_and_grads()
    test_prefill_invariance()
    test_token_scorer()
    test_checkpointed_scorer_and_embedding_reuse()
    test_token_step_backbone_nograd()
    test_token_step_no_read_ste()
    test_distill_checkpoint_and_lm_short_circuit()
    test_no_teacher_distill_cli()
    test_lmvt_recovery_and_train_pacing()
    test_token_scorer_positions_and_cls_exactness()
    test_flex_single_copy()
    test_flex_ste_fused()
    test_graphed_sweep()
    test_score_ema_equivalence()
    test_solver_flip_stats()
    test_deferred_recovery()
    test_flush_no_evictions()
    test_retrieval_heads()
    test_head_nominate()
    test_field_null_and_tau()
    test_head_decide()
    test_heads_v31()
    test_heads_v32()
    test_calibration_roundtrip()
    test_retrieval_cosine()
    test_infer_with_heads()
    test_checkpoint_carries_the_trigger_calibration_slot()
    test_evict_sampling_and_confirm()
    test_scorer_telemetry()
    test_scorer_ema_target()
    test_detach_scorer_emb()
    test_split_opt()
    test_score_norm()
    test_credit_occ_norm()
    test_ema_ecur_cli_smoke()
    test_stab_flags_cli_smoke()
    test_fixed_schedule_plan()
    test_fixed_schedule_cli()
    test_seg_bias_flag()
    test_anneal_limits()
    test_anneal_cli_smoke()
    test_recency_baseline()
    test_overfit_frozen()
    test_overfit_parallel()
    print("all parallel-equivalence checks passed")
