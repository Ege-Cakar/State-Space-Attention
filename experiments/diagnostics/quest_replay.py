"""quest_replay — the decisive post-hoc test:
does a training-free Quest bound rank truly-helpful evicted chunks where the trained heads could not?

For one saved SSA checkpoint, on fresh never-seen rows:
  1. Run the deployed policy (scorer sweep) and find FAILING rows (teacher-forced answer loss above
     the checkpoint's own recovery trigger).
  2. Ground truth by exhaustive verified counterfactual: for every evicted chunk of a failing row,
     re-run the sweep with that chunk force-kept (the same 'keep c and let the policy act' edit
     recovery uses) and a fresh forward. A chunk is a POSITIVE if the row's answer becomes exact
     ("pass") — the relative-improvement labeling is reported alongside ("rel").
  3. Score every candidate three ways from ONE hooked forward of the ORIGINAL row (the parallel
     trainer computes all positions' keys whether or not they were evicted):
       quest   sum_i max(q_i m_i, q_i M_i) over the chunk's POST-RoPE key extrema — the
               training-free upper bound (Quest, arXiv 2406.10774 §3.4), per (layer, head),
               aggregated by max and by mean over the 16 (layer, head) maps.
       exact   max true logit q·k over the chunk's rotated keys — the oracle that separates
               "bound too loose" from "the query carries no signal".
       (the trained heads' 0.58-0.60, the margin rule's 0.500, and the randomized-tail ceiling
        0.727-0.855 are the external comparison constants; they are printed, not recomputed.)
  4. Per-event rank AUC (mid-rank ties) over each failing row's candidate set; mean over events.

Queries: the row's answer-position q vectors (rotated at their own positions); a chunk's score is
the max over answer positions — a chunk matters if ANY answer query wants it. The learned slot
bias is excluded: it attaches to residency slots, which an evicted chunk does not have.

    uv run --no-sync python experiments/diagnostics/quest_replay.py CKPT.pt \
        --examples 256 --device cuda --json quest_replay.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from needle_task.config import DataConfig, add_data_extra_args, assoc_recall_kwargs, max_example_len, parse_range  # noqa: E402
from needle_task.data import CharTokenizer, NeedleDataset, collate_examples  # noqa: E402
from needle_task.ssa import apply_rope, build_ssa_model, rope_tables  # noqa: E402
from needle_task.ssa_parallel import (TokenScorer, cat_memberships, forward_parallel,  # noqa: E402
                                      frozen_features, n_chunks, sweep_decisions)


def data_ns(saved):
    p = argparse.ArgumentParser(); add_data_extra_args(p)
    ns = p.parse_args([])
    for k, v in vars(saved).items():
        setattr(ns, k, v)
    return ns


def answer_loss(logits, ids, amask):
    """Per-example mean cross-entropy over answer positions (next-token convention)."""
    lp = torch.log_softmax(logits[:, :-1], -1)
    tok = lp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    m = amask[:, 1:].float()
    return -(tok * m).sum(1) / m.sum(1).clamp(min=1)


def answer_exact(logits, ids, amask):
    pred = logits[:, :-1].argmax(-1)
    m = amask[:, 1:]
    return ((pred == ids[:, 1:]) | ~m).all(1)


def rank_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Mid-rank AUC over one candidate set (labels: bool positives)."""
    order = scores.argsort()
    ranks = torch.empty_like(order, dtype=torch.float)
    ranks[order] = torch.arange(len(scores), dtype=torch.float)
    for v in scores.unique():                                  # mid-ranks on ties
        m = scores == v
        ranks[m] = ranks[m].mean()
    pos, neg = labels, ~labels
    if not pos.any() or not neg.any():
        return float("nan")
    u = ranks[pos].sum() - pos.sum() * (pos.sum() - 1) / 2
    return float(u / (pos.sum() * neg.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--examples", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-events", type=int, default=200)
    ap.add_argument("--rel", type=float, default=0.2,
                    help="relative-improvement bar for the rel labeling")
    ap.add_argument("--cf-batch", type=int, default=64,
                    help="counterfactual rows per forward (memory bound)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json")
    args = ap.parse_args()
    device = torch.device(args.device)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ns = data_ns(argparse.Namespace(**ck["args"]) if isinstance(ck["args"], dict) else ck["args"])
    assert getattr(ns, "scorer_mode", "semi") == "semi" and "scorer_state_dict" in ck, \
        "quest_replay needs a semi-arm SSA checkpoint (deployed policy = TokenScorer sweep)"
    cfg = DataConfig(task=ns.task, haystack=ns.haystack, train_examples=args.examples,
                     context_length=parse_range(str(ns.context_length)),
                     num_needles=parse_range(str(ns.num_needles)),
                     needle_length=parse_range(str(ns.needle_length)), max_seq_len=10**6,
                     payload_vocab_size=ns.payload_vocab_size, seed=ns.seed + 7777,
                     **assoc_recall_kwargs(ns))
    tok = CharTokenizer(cfg)
    from needle_task.train import model_config
    mk = model_config(ns, tok.vocab_size)
    mk["max_seq_len"] = max(mk["max_seq_len"], max_example_len(cfg) + 8)
    model = build_ssa_model(pad_id=tok.pad_id, score_ema=getattr(ns, "score_ema", 0.0), **mk).to(device)
    model.scorer = torch.nn.Identity()
    model.load_state_dict(ck["model_state_dict"])
    scorer = TokenScorer(model.cfg, dim=ns.scorer_dim, layers=ns.scorer_layers).to(device)
    scorer.load_state_dict(ck["scorer_state_dict"])
    model.eval(); scorer.eval()
    C, H = model.cfg.chunk_size, model.cfg.n_heads
    Dh = model.cfg.d_model // H
    trigger = float(getattr(ns, "recovery_trigger", 0.5))

    # hooks: capture every layer's qkv output during the plain forward
    grabs = {}
    hooks = [blk.attn.qkv.register_forward_hook(
        (lambda i: (lambda m, a, out: grabs.__setitem__(i, out.detach())))(i))
        for i, blk in enumerate(model.blocks)]

    def qk_rotated(B, L):
        """Per layer: rotated q, k [B, H, L, Dh] from the captured qkv, using forward_parallel's
        own rope construction (original positions)."""
        T = n_chunks(L, C)
        own_cos, own_sin = rope_tables(torch.arange(T * C, device=device).view(T, C), Dh,
                                       model.cfg.rope_theta, grabs[0].dtype)
        out = []
        for i in range(len(model.blocks)):
            qkv = grabs[i][:, :T * C].view(B, T, C, 3, H, Dh).permute(3, 0, 1, 4, 2, 5)
            q = apply_rope(qkv[0], own_cos[None, :, None], own_sin[None, :, None])
            k = apply_rope(qkv[1], own_cos[None, :, None], own_sin[None, :, None])
            flat = lambda z: z.permute(0, 2, 1, 3, 4).reshape(B, H, T * C, Dh)
            out.append((flat(q)[:, :, :L], flat(k)[:, :, :L]))
        return out

    ds = NeedleDataset(cfg, "train", tok)                      # never-seen data at seed+7777
    def mask_fn(ids):
        feats = frozen_features(model, ids, "tokens")
        return sweep_decisions(scorer, feats, feats.size(1), model.cfg)

    events = []
    funnel = dict(rows=0, failing=0, with_cands=0, pass_pos=0, rel_pos=0, best_rel=[])
    with torch.no_grad():
        for lo in range(0, min(args.examples, len(ds)), args.batch_size):
            items = [ds[i] for i in range(lo, min(lo + args.batch_size, args.examples, len(ds)))]
            batch = collate_examples(items, pad_id=tok.pad_id)
            ids = batch["input_ids"].to(device)
            amask = batch["answer_mask"].to(device)
            B, L = ids.shape
            mem = mask_fn(ids)
            grabs.clear()
            logits = forward_parallel(model, ids, mem)
            qk = qk_rotated(B, L)
            base_loss = answer_loss(logits, ids, amask)
            base_ok = answer_exact(logits, ids, amask)
            fail = ((base_loss > trigger) & ~base_ok).nonzero().flatten().tolist()
            funnel["rows"] += B; funnel["failing"] += len(fail)
            for b in fail:
                if len(events) >= args.max_events:
                    break
                cands = mem.decisions[b].unique()
                cands = cands[cands >= 0]
                if len(cands) < 3:
                    continue
                funnel["with_cands"] += 1
                # exhaustive verified counterfactual: one protected sweep + forward per candidate,
                # sliced so long-context checkpoints (hundreds of candidates) never exceed a
                # training-batch-sized forward
                closs, cok = [], []
                for s in range(0, len(cands), args.cf_batch):
                    cs = cands[s:s + args.cf_batch]
                    rep = ids[b].expand(len(cs), -1).contiguous()
                    pmem = sweep_decisions(scorer, frozen_features(model, rep, "tokens"),
                                           n_chunks(L, C), model.cfg, protect=cs)
                    clog = forward_parallel(model, rep, pmem)
                    closs.append(answer_loss(clog, rep, amask[b].expand(len(cs), -1)))
                    cok.append(answer_exact(clog, rep, amask[b].expand(len(cs), -1)))
                closs, cok = torch.cat(closs), torch.cat(cok)
                pass_lab = cok
                rel = (base_loss[b] - closs) / base_loss[b].clamp(min=1e-6)
                rel_lab = rel > args.rel
                funnel["best_rel"].append(float(rel.max()))
                funnel["pass_pos"] += int(pass_lab.any()); funnel["rel_pos"] += int(rel_lab.any())
                if not pass_lab.any():
                    if not rel_lab.any():
                        continue                               # nothing recoverable: no event
                # scores from the ORIGINAL forward's captured keys
                ans_pos = amask[b].nonzero().flatten()
                ev = {"quest": {}, "exact": {}}
                for li, (q, k) in enumerate(qk):
                    qb = q[b][:, ans_pos]                      # [H, A, Dh]
                    for h in range(H):
                        qh = qb[h]                             # [A, Dh]
                        s_quest, s_exact = [], []
                        for c in cands.tolist():
                            kk = k[b, h, c * C:(c + 1) * C]    # [<=C, Dh] rotated keys of chunk c
                            mn, mx = kk.min(0).values, kk.max(0).values
                            bound = torch.maximum(qh * mn, qh * mx).sum(-1).max()
                            s_quest.append(bound)
                            s_exact.append((qh @ kk.T).max())
                        ev["quest"][(li, h)] = torch.stack(s_quest)
                        ev["exact"][(li, h)] = torch.stack(s_exact)
                events.append(dict(scores=ev, pass_lab=pass_lab.cpu(), rel_lab=rel_lab.cpu()))
            if len(events) >= args.max_events:
                break
    for h in hooks:
        h.remove()

    br = sorted(funnel.pop("best_rel"))
    funnel["median_best_rel"] = round(br[len(br) // 2], 4) if br else None
    if not events:
        print("no scoreable events (no failing rows with recoverable candidates)")
        print("funnel:", json.dumps(funnel)); return
    out = {"funnel": funnel}
    for kind in ("quest", "exact"):
        for lab_name in ("pass_lab", "rel_lab"):
            per_lh, agg_max, agg_mean = {}, [], []
            for evd in events:
                lab = evd[lab_name]
                if not lab.any() or lab.all():
                    continue
                mats = torch.stack([evd["scores"][kind][lh].cpu() for lh in sorted(evd["scores"][kind])])
                for j, lh in enumerate(sorted(evd["scores"][kind])):
                    per_lh.setdefault(lh, []).append(rank_auc(mats[j], lab))
                agg_max.append(rank_auc(mats.max(0).values, lab))
                agg_mean.append(rank_auc(mats.mean(0), lab))
            mean = lambda v: round(sum(v) / len(v), 4) if v else None
            out[f"{kind}_{lab_name}"] = dict(
                agg_max=mean(agg_max), agg_mean=mean(agg_mean), n_events=len(agg_max),
                best_single_lh=max(((str(lh), mean(v)) for lh, v in per_lh.items()),
                                   key=lambda t: t[1] or 0) if per_lh else None)
    out["n_events_total"] = len(events)
    out["comparison_constants"] = dict(heads="0.58-0.60", margin_rule=0.500,
                                       randomized_tail_ceiling="0.727-0.855", chance=0.5)
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
