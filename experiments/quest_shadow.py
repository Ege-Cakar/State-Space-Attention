"""quest_shadow — Quest logged against the exhaustive search, inside training (--quest-shadow).

As of 2026-08-16 (after the replay GO): heads don't exist, the exhaustive
verified search stays authoritative, and every flush logs how much the training-free Quest
bound (arXiv 2406.10774) WOULD have gotten right. Two deployment questions accumulate answers
in ordinary telemetry:

  proposal   would Quest's top-ranked evicted chunk have been the search's verified fix?
             (train/quest_top1, train/quest_auc per event, train/quest_exact_auc = the
             query-conditioned ceiling — 'bound too loose' vs 'no signal')
  trigger    the one-sided certificate statistic — best evicted-chunk bound minus the best
             answer-time in-memory exact logit — logged with the row's verified outcome, so
             the deployment trigger's operating curve falls out of training for free
             (train/quest_trigger_auc).

Costs one hooked no-grad flush forward's captured qkv (freed before the search) and two
einsums per layer. Scores use the replay's exact semantics: post-rotation channel extrema per
chunk, answer-position queries at their own positions, a chunk matters if ANY answer query
wants it, max-aggregation over the (layer, head) maps (the replay's winning aggregation; slot
bias excluded — an evicted chunk has no residency slot).
"""

from __future__ import annotations

import torch

from experiments.diagnostics.quest_replay import rank_auc


def install_qkv_hooks(model):
    """Capture every layer's qkv during the next forward. Caller removes the hooks."""
    grabs = {}
    hooks = [blk.attn.qkv.register_forward_hook(
        (lambda i: (lambda m, a, out: grabs.__setitem__(i, out.detach())))(i))
        for i, blk in enumerate(model.blocks)]
    return grabs, hooks


def _chunk_mask(idx: torch.Tensor, valid: torch.Tensor, B: int, T: int, dev) -> torch.Tensor:
    """[B, T] bool from per-row chunk-id lists (invalid entries routed to a dummy column)."""
    m = torch.zeros(B, T + 1, dtype=torch.bool, device=dev)
    if idx.numel():
        m.scatter_(1, idx.masked_fill(~valid, T).long(), valid)
    return m[:, :T]


@torch.no_grad()
def flush_scores(model, ids, amask, mem, grabs) -> dict:
    """Per-row [B, T] tables (bound, exact — max over answer queries and over all (layer, head)
    maps) plus the trigger statistic [B]. Everything from the flush forward's own qkv."""
    from needle_task.ssa import apply_rope, rope_tables
    cfg = model.cfg
    B = ids.size(0)
    C, H, Dh = cfg.chunk_size, cfg.n_heads, cfg.d_model // cfg.n_heads
    T, dev = mem.residents.size(1), ids.device
    cos, sin = rope_tables(torch.arange(T * C, device=dev).view(T, C), Dh,
                           cfg.rope_theta, grabs[0].dtype)
    A = int(amask.sum(1).max())
    ai = amask.long().argsort(dim=1, descending=True, stable=True)[:, :A]  # answer positions
    av = torch.arange(A, device=dev)[None] < amask.sum(1, keepdim=True)    # [B, A] valid
    bound = exact = None
    for i in range(len(model.blocks)):
        qkv = grabs[i][:, :T * C].view(B, T, C, 3, H, Dh).permute(3, 0, 1, 4, 2, 5)
        q = apply_rope(qkv[0], cos[None, :, None], sin[None, :, None])
        k = apply_rope(qkv[1], cos[None, :, None], sin[None, :, None])
        kf = k.permute(0, 2, 1, 3, 4)                                      # [B, H, T, C, Dh]
        mn, mx = kf.min(3).values, kf.max(3).values                        # channel extrema
        qf = q.permute(0, 2, 1, 3, 4).reshape(B, H, T * C, Dh)
        qa = qf.gather(2, ai[:, None, :, None].expand(B, H, A, Dh))        # [B, H, A, Dh]
        # sum_i max(q_i mn_i, q_i mx_i) == relu(q) @ mx + (q - relu(q)) @ mn
        b_l = torch.einsum("bhad,bhtd->bhat", qa.clamp(min=0), mx) \
            + torch.einsum("bhad,bhtd->bhat", qa.clamp(max=0), mn)
        e_l = torch.einsum("bhad,bhtcd->bhatc", qa, kf).amax(-1)
        kill = ~av[:, None, :, None]
        b_l = b_l.masked_fill(kill, float("-inf")).amax(2).amax(1)         # [B, T]
        e_l = e_l.masked_fill(kill, float("-inf")).amax(2).amax(1)
        bound = b_l if bound is None else torch.maximum(bound, b_l)
        exact = e_l if exact is None else torch.maximum(exact, e_l)
    evd = _chunk_mask(mem.decisions, mem.decisions >= 0, B, T, dev)
    res = mem.residents[:, -1]                                             # answer-time memory
    resv = mem.valid[-1][None].expand(B, -1) & (res >= 0)
    resm = _chunk_mask(res, resv, B, T, dev)
    trig = bound.masked_fill(~evd, float("-inf")).amax(1) \
        - exact.masked_fill(~resm, float("-inf")).amax(1)
    return dict(bound=bound.cpu(), exact=exact.cpu(), trig=trig.cpu(), C=C)


def join_outcomes(qs: dict, ev: dict, acc: dict) -> None:
    """Label the flush's score tables with the search's verified outcomes and accumulate.
    Candidates in ev are TOKEN-START indices (the plan convention) -> chunk id = start // C."""
    C = qs["C"]
    acc_by: dict[int, set] = {}
    for b, cs, *_ in ev.get("accepted", []):
        acc_by.setdefault(int(b), set()).add(int(cs) // C)
    for b, cands in ev.get("searched", []):
        b = int(b)
        ch = sorted({int(c) // C for c in cands})
        if not ch:
            continue
        stat = float(qs["trig"][b])
        if stat == stat and stat != float("-inf"):                         # rows with no evicted
            acc["trig"].append((stat, bool(acc_by.get(b))))                # chunk carry no signal
        pos = acc_by.get(b, set())
        if pos and not set(ch) <= pos:                                     # rankable event
            s, e = qs["bound"][b, ch], qs["exact"][b, ch]
            lab = torch.tensor([c in pos for c in ch])
            acc["top1"].append(float(ch[int(s.argmax())] in pos))
            acc["auc"].append(rank_auc(s, lab))
            acc["exact_auc"].append(rank_auc(e, lab))


def epoch_metrics(acc: dict) -> dict:
    """Drain the accumulator into wandb-ready keys (empty dict when nothing happened)."""
    out = {}
    if acc["auc"]:
        n = len(acc["auc"])
        out.update({"train/quest_top1": sum(acc["top1"]) / n,
                    "train/quest_auc": sum(acc["auc"]) / n,
                    "train/quest_exact_auc": sum(acc["exact_auc"]) / n,
                    "train/quest_events": n})
    labs = [l for _, l in acc["trig"]]
    if labs and 0 < sum(labs) < len(labs):
        out["train/quest_trigger_auc"] = rank_auc(torch.tensor([s for s, _ in acc["trig"]]),
                                                  torch.tensor(labs))
    for k in acc:
        acc[k].clear()
    return out
