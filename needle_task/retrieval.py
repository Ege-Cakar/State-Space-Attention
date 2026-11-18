"""Recovery v2: retrieval heads trained by the counterfactual search (search-as-teacher).

Three passengers on top of the unchanged eviction policy:
a per-chunk SUMMARY (one d_r vector per chunk, from mean token embeddings or mean backbone
hiddens — the store that outlives eviction), a QUERY head (trigger-position representation ->
d_r; retrieval score = dot against summaries), and a TRIGGER head (same representation ->
"would retrieval reduce the loss here"). Training labels are free: every accepted recovery
event (b, C*) is an InfoNCE example (C*'s summary positive, the other searched candidates
negatives) and a BCE example for the trigger (fired-and-accepted = 1, fired-and-rejected or
quiet = 0). Head inputs are DETACHED — phase-1 training cannot perturb the model.

Phase 2 (--retrieve-propose k): the query head ORDERS the candidate plan, recovery verifies
its top-k with the usual counterfactual forwards, and the existing fallback machinery
searches the complement when the proposals fail — correctness never depends on head quality;
a bad head just costs the fallback forwards."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


SET_ARCHES = ("v31", "v32")            # arches whose readout is the set block (and whose trigger
                                       # therefore also takes the 2 store-margin features)


class SetReadout(nn.Module):
    """v3.1 conditioned readout: the M resident summaries
    self-attend once per CHUNK STEP — contextualizing the SET (redundancy, coverage) with no
    positional encoding, since memory slots are unordered; permutation invariance is by
    construction — then a CLS token projected from each position's hidden reads the mixed set
    once. Encoder-then-read staging: the M x M mix runs per step and is shared by the C
    positions inside that chunk; the per-position part is a single cross-attention query, the
    same cost shape as the v3.0 dot-product readout. Replaces v3.0's attention-GATED read,
    whose softmax destroyed the present-but-unattended signal (a resident the model ignored
    vanished from the representation — exactly what a searcher needs to see)."""

    def __init__(self, d_model: int, d_r: int, n_heads: int = 4):
        super().__init__()
        self.h2q = nn.Linear(d_model, d_r)                     # the position's CLS token
        self.null = nn.Parameter(torch.zeros(d_r))             # always-valid slot: fully masked
        self.ln1, self.ln2 = nn.LayerNorm(d_r), nn.LayerNorm(d_r)   # attention rows emit NaN
        self.mix = nn.MultiheadAttention(d_r, n_heads, batch_first=True)   # ACTIVATIONS, which
        self.mlp = nn.Sequential(nn.Linear(d_r, d_r), nn.GELU(), nn.Linear(d_r, d_r))  # poison
        self.read = nn.MultiheadAttention(d_r, n_heads, batch_first=True)  # weight grads even
                                                               # when outputs are nan_to_num'd

    def forward(self, hf: torch.Tensor, keys: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """hf [B, L, d_model] position hiddens; keys [B, T, M, d_r] resident summaries per
        step; valid [T, M] slot mask -> [B, L, d_r]. The learned null slot keeps every
        attention row non-empty (NaN-free forward AND backward); empty-memory steps still
        read exact zeros (the v3.0 convention) via the final mask."""
        B, T, M, d = keys.shape
        C = hf.size(1) // T
        pad = torch.cat([torch.zeros(B * T, 1, dtype=torch.bool, device=keys.device),
                         ~valid[None].expand(B, -1, -1).reshape(B * T, M)], dim=1)
        ks = torch.cat([self.null.expand(B * T, 1, d), keys.reshape(B * T, M, d)], dim=1)
        mixed, _ = self.mix(self.ln1(ks), self.ln1(ks), self.ln1(ks), key_padding_mask=pad)
        ks = ks + mixed
        ks = ks + self.mlp(self.ln2(ks))
        q = self.h2q(hf).view(B, T, C, d).reshape(B * T, C, d)
        read, _ = self.read(q, ks, ks, key_padding_mask=pad)
        empty = ~valid.any(1)                                  # [T]: no residents at this step
        read = read.reshape(B, T, C, d).masked_fill(empty[None, :, None, None], 0.0)
        return read.reshape(B, T * C, d)


class SetReadoutV32(nn.Module):
    """v32 conditioned readout (the originally intended design): the
    projected hidden joins the mix AS A TOKEN and the read is taken at that token's own output
    position — the "logit at the n+1th position". Why v3.1 is not enough: its M residents
    self-attend BEFORE the hidden is ever seen, so the mixed set can only express
    query-INDEPENDENT structure (general redundancy, coverage). It cannot say "this resident is
    redundant GIVEN what the model needed here", nor "both look relevant but only one is
    on-topic" — in v3.1 the query enters only as the final cross-attention probe, so the set's
    own representation is the same whatever the model was reaching for. Appending the hidden
    makes every resident's contextualized representation a function of the query, which is the
    entire point. Cost: the mix can no longer be shared by the C positions of a chunk step (the
    hidden differs per position), so it is C x the v3.1 attention work — position_reps runs it
    under grad checkpointing for exactly that reason."""

    def __init__(self, d_model: int, d_r: int, n_heads: int = 4):
        super().__init__()
        self.h2q = nn.Linear(d_model, d_r)                     # the hidden's own token in the set
        self.null = nn.Parameter(torch.zeros(d_r))             # v3.1 parity, and inert here: the
        self.ln1, self.ln2 = nn.LayerNorm(d_r), nn.LayerNorm(d_r)   # hidden token is always valid,
        self.mix = nn.MultiheadAttention(d_r, n_heads, batch_first=True)   # so no row can ever be
        self.mlp = nn.Sequential(nn.Linear(d_r, d_r), nn.GELU(), nn.Linear(d_r, d_r))   # fully
                                                               # masked and v3.1's NaN hazard
                                                               # cannot arise at all

    def forward(self, hf: torch.Tensor, keys: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """SetReadout's signature exactly (position_reps calls either): hf [B, L, d_model], keys
        [B, T, M, d_r], valid [T, M] -> [B, L, d_r]. Rows are PER POSITION (B*L of them, not
        B*T), each a length-(M+2) token sequence [null ; M resident summaries ; h2q(hidden)]; no
        positional encoding over the slots (memory is unordered, permutation invariance is
        tested), invalid pre-fill slots masked, and empty-memory steps still read exact zeros
        (the v3.0/v3.1 convention) so the three arches stay comparable."""
        B, T, M, d = keys.shape
        C = hf.size(1) // T
        R = B * T * C
        one = torch.zeros(R, 1, dtype=torch.bool, device=keys.device)   # null / hidden: never masked
        pad = torch.cat([one, ~valid[None, :, None].expand(B, T, C, M).reshape(R, M), one], dim=1)
        ks = torch.cat([self.null.expand(R, 1, d),
                        keys[:, :, None].expand(B, T, C, M, d).reshape(R, M, d),
                        self.h2q(hf).reshape(R, 1, d)], dim=1)          # [R, M+2, d]
        mixed, _ = self.mix(self.ln1(ks), self.ln1(ks), self.ln1(ks), key_padding_mask=pad)
        ks = ks + mixed
        ks = ks + self.mlp(self.ln2(ks))
        empty = ~valid.any(1)                                  # [T]: no residents at this step
        read = ks[:, -1].view(B, T, C, d).masked_fill(empty[None, :, None, None], 0.0)
        return read.reshape(B, T * C, d)                       # the appended token's own output


class RetrievalHeads(nn.Module):
    def __init__(self, d_model: int, d_sum: int, d_r: int = 128, temp: float = 0.1,
                 arch: str = "v30"):
        super().__init__()
        self.arch = arch
        self.sum_proj = nn.Linear(d_sum, d_r)                  # chunk summary -> store vector
        self.res_q = nn.Linear(d_model, d_r)                   # v3.0 resident-readout attention query
        self.query = nn.Sequential(nn.Linear(d_model + d_r, d_r), nn.GELU(), nn.Linear(d_r, d_r))
        # v3.1 trigger additionally sees the store margins (best evicted match, best resident
        # match) — the retrievability signal; the query head must NOT (it produced them).
        self.trigger = nn.Sequential(nn.Linear(d_model + d_r + (2 if arch in SET_ARCHES else 0), d_r),
                                     nn.GELU(), nn.Linear(d_r, 1))
        # v32 keeps every v3.1 semantic (store margins, slot masking, zero-on-empty) and changes
        # only the readout: the hidden mixes IN as a token instead of probing an already-mixed set.
        if arch in SET_ARCHES:
            self.set_read = (SetReadout if arch == "v31" else SetReadoutV32)(d_model, d_r)
        self.temp = temp

    def summaries(self, vecs: torch.Tensor) -> torch.Tensor:
        """[B, T, d_sum] per-chunk summary vectors (see summary_vectors) -> [B, T, d_r] store."""
        return self.sum_proj(vecs.detach())

    def condition(self, store: torch.Tensor, residents: torch.Tensor, valid: torch.Tensor,
                  rep_h: torch.Tensor) -> torch.Tensor:
        """The heads' full input: [predicting-position hidden ; attention readout
        over the summaries of the chunks CURRENTLY IN MEMORY] — "what do I need" conditioned
        on "what do I already have". Single-head attention: query from
        the hidden, keys/values = the M residents' store vectors; invalid (pre-fill) slots
        masked; no residents at all -> zero readout. Gradients touch head parameters only
        (rep_h and the store are detached at their sources)."""
        keys = store.gather(1, residents.clamp(min=0)[..., None].expand(-1, -1, store.size(-1)))
        logit = (keys @ self.res_q(rep_h)[..., None]).squeeze(-1) / keys.size(-1) ** 0.5
        logit = logit.masked_fill(~valid[None, : logit.size(1)], float("-inf"))
        if bool(valid.any()):
            read = (torch.softmax(logit, dim=1)[..., None] * keys).sum(1)
        else:
            read = keys.new_zeros(keys.size(0), keys.size(-1))
        return torch.cat([rep_h, read], dim=-1)

    def rep(self, h: torch.Tensor, pred_mask: torch.Tensor, token_loss: torch.Tensor | None = None,
            k: int = 1) -> torch.Tensor:
        """The heads' model-side input: THE hidden vector the model used
        to predict the failed token — position t's final hidden, the one projected to logits
        for token t+1. Single position (k=1 default), never a position that has consumed the
        token being predicted (at decode the trigger fires before it exists), detached so the
        heads learn to READ the model's uncertainty without muddying it. k>1 (mean over the k
        worst predicting positions) and multi-depth/attention-signal inputs are
        ablation territory, not defaults. Without token_loss: plain masked mean over pred_mask
        (short task answers only — never LM text). h [B, T, C, d] -> [B, d]."""
        B, T, C, d = h.shape
        hf = h.detach().reshape(B, T * C, d)[:, : pred_mask.size(1)]
        m = pred_mask[:, : hf.size(1)].float()
        if token_loss is not None:
            tl = token_loss[:, : hf.size(1)].masked_fill(m == 0, float("-inf"))
            idx = tl.topk(min(k, tl.size(1)), dim=1).indices
            sel = torch.zeros_like(m).scatter(1, idx, 1.0) * m
            m = torch.where(sel.sum(1, keepdim=True) > 0, sel, m)   # all-masked rows: fall back
        return (hf * m[..., None]).sum(1) / m.sum(1).clamp(min=1)[:, None]

    def scores(self, store: torch.Tensor, rep: torch.Tensor) -> torch.Tensor:
        """Retrieval scores over the store: [B, T, d_r] x [B, d_r] -> [B, T]."""
        return torch.einsum("btd,bd->bt", store, self.query(rep)) / self.temp


def position_reps(heads: RetrievalHeads, store: torch.Tensor, h: torch.Tensor,
                  mem, grad_checkpoint: bool = False) -> torch.Tensor:
    """Per-POSITION conditioned reps [B, L, d_model + d_r]: every predicting position's hidden
    concatenated with a readout over the summaries of the chunks resident AT that position's
    chunk step (mem.residents[:, t//C]) — the deployment shape (at decode, this is computed
    for 'now'). Steps whose memory is still empty get a zero readout. v3.0: single-round
    attention-gated readout; v3.1: SetReadout (per-step set mixing + per-position CLS read);
    v32: SetReadoutV32 (the hidden mixes IN, read at its own token) — C x v3.1's attention work
    because the mix is per position, so grad_checkpoint is expected for v32 runs (both set
    arches ride the same checkpoint, which is what keeps peak activation bounded)."""
    B, T, C, d = h.shape
    hf = h.detach().reshape(B, T * C, d)                       # [B, L, d]
    def readout(hf_, store_, residents, valid):
        keys_ = store_.gather(1, residents.clamp(min=0).reshape(B, -1)[..., None]
                             .expand(-1, -1, store_.size(-1))).view(B, T, -1, store_.size(-1))
        return heads.set_read(hf_, keys_, valid)
    if heads.arch in SET_ARCHES:
        read = (torch.utils.checkpoint.checkpoint(readout, hf, store, mem.residents, mem.valid,
                                                  use_reentrant=False)
                if grad_checkpoint and torch.is_grad_enabled()
                else readout(hf, store, mem.residents, mem.valid))
        return torch.cat([hf, read], dim=-1)
    keys = store.gather(1, mem.residents.clamp(min=0).reshape(B, -1)[..., None]
                        .expand(-1, -1, store.size(-1))).view(B, T, -1, store.size(-1))   # [B,T,M,d_r]
    q = heads.res_q(hf).view(B, T, C, -1)                      # [B, T, C, d_r]
    logit = torch.einsum("btcd,btmd->btcm", q, keys) / keys.size(-1) ** 0.5
    logit = logit.masked_fill(~mem.valid[None, :, None, :], float("-inf"))
    att = torch.softmax(logit, dim=-1)
    att = torch.nan_to_num(att, nan=0.0)                       # empty-memory steps: zero readout
    read = torch.einsum("btcm,btmd->btcd", att, keys).reshape(B, T * C, -1)
    return torch.cat([hf, read], dim=-1)


def chunk_visibility(mem, Tc: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """THE evicted/resident partition of the store, per (row, chunk step): (evicted, resident),
    each [B, T, Tc]. Chunk j counts as EVICTED at step t iff it was produced before the window
    (j <= t - w) and is not resident at t. Factored out of store_margins so the DEPLOYMENT
    selector (parallel_train.infer_with_heads) draws its candidates from exactly the set the
    trigger's retrievability feature was trained on — two definitions of "evicted" that drift
    apart would silently decouple the trigger from what the query head may fetch. The bound is
    inclusive, as the feature has always had it; the selector tightens it by one step (chunk t-w
    is admitted AT step t, so it is still window-visible and has no eviction event to undo)."""
    B, T, _ = mem.residents.shape
    dev = mem.residents.device
    res = torch.zeros(B, T, Tc + 1, dtype=torch.bool, device=dev)        # dummy col: invalid slots
    idx = torch.where(mem.valid[None].expand(B, -1, -1), mem.residents.clamp(min=0),
                      torch.full_like(mem.residents, Tc))
    res.scatter_(2, idx, torch.ones_like(idx, dtype=torch.bool))
    res = res[..., :Tc]
    seen = torch.arange(Tc, device=dev)[None] <= (torch.arange(T, device=dev)[:, None] - w)
    return seen[None] & ~res, res


def retrieval_cosine(store: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """DEPLOYMENT retrieval score: cosine similarity between the query head's search vector(s)
    q [B, d_r] and every chunk's store vector [B, T, d_r] -> [B, T]. Deliberately NOT
    RetrievalHeads.scores (dot / temp, which stays exactly as the InfoNCE trains it and as
    training-time proposals rank with): a fixed similarity threshold or top-k at inference must
    be SCALE-FREE, and the dot product's scale drifts over training — InfoNCE only constrains
    contrasts within one event, never magnitudes across them — in exactly the way the raw
    trigger logit's does (hence the Platt fit for the other head). Zero-norm rows read 0."""
    n = lambda x: x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)      # zero vector -> 0, not NaN
    return torch.einsum("btd,bd->bt", n(store), n(q))


def store_margins(u: torch.Tensor, store: torch.Tensor, mem, w: int) -> torch.Tensor:
    """v3.1 trigger features [B, L, 2]: per position, (best match among EVICTED chunks, best
    match among RESIDENT chunks) between the query head's vector u and the store — the
    retrievability signal ('the chunk I want exists AND is not visible'). Evicted at step t =
    produced before the window (chunk j <= t - w) and not resident. Empty sets read 0."""
    B, L, d = u.shape
    Tc = store.size(1)
    sc = torch.einsum("bld,btd->blt", u, store) / d ** 0.5     # [B, L, Tc]
    T = mem.valid.size(0)
    ev, res = chunk_visibility(mem, Tc, w)
    C = L // T
    sc = sc.view(B, T, C, Tc)
    best_e = sc.masked_fill(~ev[:, :, None], float("-inf")).amax(-1).reshape(B, L)
    best_r = sc.masked_fill(~res[:, :, None], float("-inf")).amax(-1).reshape(B, L)
    zero = torch.zeros_like(best_e)
    return torch.stack([torch.where(best_e.isinf(), zero, best_e),
                        torch.where(best_r.isinf(), zero, best_r)], dim=-1)


def trigger_features(heads: RetrievalHeads, z: torch.Tensor, store: torch.Tensor,
                     mem, w: int) -> torch.Tensor:
    """The trigger head's input: z itself for v3.0; z ++ store_margins for v3.1 and v32 (v32
    changes the readout only, so it keeps every other v3.1 semantic). The margins are computed
    fully under no_grad — the trigger consumes retrievability as a given FEATURE; letting its
    BCE pull the query head (or the store projection) would muddy the InfoNCE teacher."""
    if heads.arch not in SET_ARCHES:
        return z
    with torch.no_grad():
        m = store_margins(heads.query(z), store, mem, w)
    return torch.cat([z, m], dim=-1)


def nominate(heads: RetrievalHeads, z: torch.Tensor,
             pred_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Head-NOMINATED events (no thresholds anywhere): per-position trigger logits over the
    conditioned reps, max-pooled per example -> (score [B], anchor position [B]). Callers
    top-k the scores under the existing search budget — rank-under-budget is what makes the
    head-decides design spiral-proof: an untrained head still nominates k rows every step,
    so the teacher labels never dry up."""
    trig = heads.trigger(z[:, : pred_mask.size(1)]).squeeze(-1)
    return trig.masked_fill(~pred_mask, float("-inf")).max(dim=1)


def anchor_window(anchors: torch.Tensor, L: int, horizon: int) -> torch.Tensor:
    """Acceptance mask for position-anchored recovery: TARGET positions [p+1, p+1+horizon) for
    anchor p — the failed prediction itself plus horizon-1 teacher-forced followers
    (--accept-horizon; default = chunk size). Fixed span so acceptance ratios are comparable
    across rows. [rows] -> [rows, L]."""
    pos = torch.arange(L, device=anchors.device)[None]
    lo = (anchors + 1)[:, None]
    return (pos >= lo) & (pos < lo + horizon)


def summary_vectors(source: str, scorer, feats: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """The store's per-chunk vector, per --summary-source. "cls" (THE DEFAULT): the
    TokenScorer's standalone chunk-CLS readout — a trained chunk encoder, memory-independent,
    write-once; detached so retrieval training cannot perturb the eviction scorer (passenger
    principle). "mean"/"backbone": pooled token embeddings / final hiddens — ABLATION ARMS
    ONLY; pooled representative vectors are the documented failure mode of training-free
    retrieval (Quest/InfLLM critique) and exist here to measure that gap, not to run as
    defaults."""
    if source == "cls":
        with torch.no_grad():
            return scorer.chunk_cls(feats.detach())
    return (feats if source == "mean" else h).detach().mean(2)


def failure_inputs(logits, ids, amask):
    """(pred_mask, token_loss) for rep(): the predicting-position mask (answer position p's
    failure site is p-1) and the per-position next-token loss. Shifting matters twice: the
    rep must not peek at the realized token (at decode the trigger fires before it exists),
    and on LM text the top-loss positions are what localize the failure."""
    tl = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    pm = torch.zeros_like(amask)
    pm[:, :-1] = amask[:, 1:]
    return pm, F.pad(tl, (0, 1)).masked_fill(~pm, 0.0).detach()


def retrieval_losses(heads: RetrievalHeads, store: torch.Tensor, rep: torch.Tensor,
                     events: dict, C: int, B: int, device,
                     residents: torch.Tensor | None = None,
                     rep_trigger: torch.Tensor | None = None,
                     sweep_rows: set | None = None,
                     valid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Search-as-teacher losses + agreement metrics from one recovery call's `events`
    (events["plan"]: [(b, candidate starts)]; events["accepted"]: [(b, cstar, loss)]).
    Returns (L_infonce, L_trigger, metrics). The retrieval target is the full verified-positive
    set for each row; the single-positive case is exactly ordinary InfoNCE. Trigger BCE stays
    row-binary (any accepted candidate -> 1).
    `residents` [B, M] (final resident chunk ids): also scores the MERGED trigger rule —
    fire iff max retrieval score outside memory beats the best resident match ("the chunk I
    most need is one I evicted"). Zero extra parameters; logged as margin_scores so both
    trigger designs are A/B'd on every run against the same search outcomes.

    head_top1/top4 count a hit when the top-ranked candidate is ANY verified positive, so with
    multi-positive sets their CHANCE level is |positives|/|candidates| — e.g.
    guard-off events carried ~15/56 positives, putting random at ~0.27 and inflating trust the
    same way. head_chance logs that floor and head_rank_auc the set-size-invariant skill
    (positives-vs-negatives rank AUC, 0.5 = chance at ANY set size); read top1 against chance."""
    sc = heads.scores(store, rep)                              # [B, T] retrieval scores
    acc = {}
    for b, cstar, _ in events.get("accepted", []):
        acc.setdefault(b, set()).add(cstar // C)
    lab = torch.zeros(B, device=device)
    for b in acc:
        lab[b] = 1.0
    trig_logit = heads.trigger(rep_trigger if rep_trigger is not None else rep).squeeze(-1)
    # ^ rep(+margins in v3.1) = conditioned inputs: grads reach head params only
    L_trig = F.binary_cross_entropy_with_logits(trig_logit, lab)
    L_nce = sc.new_zeros(())
    top1 = top4 = 0; auc = chance = 0.0; auc_n = n_skill = 0
    for b, starts in events.get("plan", []):
        if b not in acc:
            continue
        cand = torch.as_tensor(starts, device=device) // C     # candidate chunk ids
        pos = torch.tensor(sorted(acc[b]), device=device)
        missing = pos[~torch.isin(pos, cand)]                  # fallback positives outside the plan
        if missing.numel():
            cand = torch.cat([cand, missing])
        logits = sc[b, cand]
        positive = torch.isin(cand, pos)
        if pos.numel() == 1:                                  # preserve the legacy single-target path exactly
            tgt = positive.float().argmax()
            L_nce = L_nce + F.cross_entropy(logits[None], tgt[None])
        else:
            L_nce = L_nce + torch.logsumexp(logits, 0) - torch.logsumexp(logits[positive], 0)
        if sweep_rows is not None and b not in sweep_rows:
            continue          # SKILL metrics on sweep rows only: a proposal
                              # row's searched set is the head's own top-k, so top1/auc are
                              # perfect by construction there — measurement, the loss is untouched
        n_skill += 1
        order = logits.argsort(descending=True)
        ranked_positive = positive[order]
        top1 += int(ranked_positive[0]); top4 += int(ranked_positive[:4].any())
        a = rank_auc(logits.detach(), positive.float())
        if a == a:            # all-positive single-candidate events return NaN:
            auc += a          # skip them and count contributors, or one event blanks
            auc_n += 1        # the epoch metric permanently
        chance += float(positive.float().mean())
    metrics = {"head_top1": top1 / max(n_skill, 1), "head_top4": top4 / max(n_skill, 1),
               "head_events": len(acc), "head_skill_events": n_skill,
               "head_rank_auc": auc / max(auc_n, 1), "head_auc_events": auc_n,
               "head_chance": chance / max(n_skill, 1),
               "head_positive_candidates": sum(map(len, acc.values())),
               "trigger_scores": trig_logit.detach(), "trigger_labels": lab}
    if residents is not None:
        with torch.no_grad():
            T_s = sc.size(1)
            if valid is not None:                              # empty slots hold -1; without the
                idx = torch.where(valid, residents, T_s)       # valid mask they clamp to chunk 0
                res = torch.zeros(B, T_s + 1, dtype=torch.bool,   # and bias margin_auc on every
                                  device=sc.device).scatter_(1, idx, True)[:, :T_s]   # short stage
            else:
                res = torch.zeros(B, T_s, dtype=torch.bool, device=sc.device)
                res.scatter_(1, residents.clamp(min=0, max=T_s - 1), True)
            s = sc.detach()
            margin = s.masked_fill(res, float("-inf")).amax(1) - s.masked_fill(~res, float("-inf")).amax(1)
        metrics["margin_scores"] = torch.nan_to_num(margin, nan=0.0, posinf=0.0, neginf=0.0)
    return L_nce / max(len(acc), 1), L_trig, metrics


def propose_plan(heads: RetrievalHeads, store: torch.Tensor, rep: torch.Tensor,
                 full_plan: list, C: int, k: int) -> list:
    """Phase 2: reorder each event's candidate starts by retrieval score, keep top-k.
    The complement stays reachable through recovery_search's existing fallback pass."""
    with torch.no_grad():
        sc = heads.scores(store, rep)                          # [B, T]
    out = []
    for b, starts in full_plan:
        s = torch.as_tensor(starts, device=sc.device)
        order = sc[b, s // C].argsort(descending=True)
        out.append((b, s[order[:k]].cpu()))
    return out


def calibrate_tau(pairs: list, precision: float, min_n: int = 32) -> float:
    """Recovery v3 trigger threshold from INDEPENDENTLY verified outcomes (sweep/audit events
    only — the trigger must not grade its own homework): the smallest logit tau whose
    empirical precision (accept rate among outcomes with logit >= tau) clears `precision`.
    +inf until min_n outcomes exist — at cold start the exploration floor supplies every
    event, so an uncalibrated trigger can neither flood nor starve anything."""
    if len(pairs) < min_n:
        return float("inf")
    best, hits = float("inf"), 0.0
    for k, p in enumerate(sorted(pairs, key=lambda q: -q[0]), 1):   # p = (logit, label[, propensity])
        hits += p[1]
        if hits / k >= precision:
            best = p[0]
    return best


def fit_platt(pairs: list, clip: float = 20.0, min_n: int = 32, l2: float = 1e-3) -> dict | None:
    """UCB trigger rule: the
    inverse-propensity-weighted Platt fit plus its Laplace covariance. pairs = (logit g,
    accepted y, firing propensity pi) from sweep-verified rows; weights min(1/pi, clip) make
    the fit a consistent estimate of p*(g) over the WHOLE logit range despite belief-directed
    firing (the selection probability is known exactly — we chose it). Returns
    {mu, sd, a, b, Hinv, tau} with the fit in standardized coordinates z = (g - mu)/sd and
    H = sum_j w_j p_j (1-p_j) x_j x_j^T + l2*I the observed information (x = [z, 1]); tau is
    the p = 0.5 crossover in raw-logit units, +inf when the slope carries no signal (logged
    for telemetry continuity). None below min_n outcomes (cold start: fire at cap)."""
    if len(pairs) < min_n:
        return None
    g = torch.tensor([p[0] for p in pairs], dtype=torch.float64)
    y = torch.tensor([p[1] for p in pairs], dtype=torch.float64)
    pr = torch.tensor([p[2] if len(p) > 2 else 1.0 for p in pairs], dtype=torch.float64)
    w = (1.0 / pr.clamp(min=1e-6)).clamp(max=clip)
    mu, sd = g.mean(), g.std().clamp(min=1e-6)
    z = (g - mu) / sd
    ab = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([ab], lr=0.1)
    for _ in range(300):
        opt.zero_grad()
        logit = ab[0] * z + ab[1]
        loss = (w * F.binary_cross_entropy_with_logits(logit, y, reduction="none")).sum() / w.sum() \
            + l2 * ab.square().sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        a, b = float(ab[0]), float(ab[1])
        p = torch.sigmoid(ab[0] * z + ab[1])
        x = torch.stack([z, torch.ones_like(z)], dim=-1)                  # [n, 2]
        H = (w * p * (1 - p))[:, None, None] * (x[:, :, None] @ x[:, None, :])
        # the information must be the Hessian of the objective ACTUALLY optimized — the
        # weight-NORMALIZED mean above (the unnormalized sum inflated H by
        # the mean weight, so the confidence band shrank by sqrt(mean w) — a factor 4.5 at the
        # clip — and optimism collapsed exactly as propensities fell; exploration starved)
        Hinv = torch.linalg.inv(H.sum(0) / w.sum() + 2 * l2 * torch.eye(2, dtype=torch.float64))
    if float(y.min()) == 1.0:                                 # degenerate windows:
        tau = float("-inf")                                   # all-positive fires
    elif float(y.max()) == 0.0 or a <= 1e-3:                  # everywhere (mirror
        tau = float("inf")                                    # calibrate_platt), all-negative
    else:                                                     # or non-positive slope never
        tau = float(mu + sd * (-b / a))
    return {"mu": float(mu), "sd": float(sd), "a": a, "b": b, "Hinv": Hinv, "tau": tau}


def ucb_fire_rate(fit: dict, g: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Per-row firing probability under the UCB-Bernoulli rule: rate = min(1, p_hat + beta*s),
    s(g)^2 = grad_w p_hat^T Hinv grad_w p_hat (delta method; grad_w p_hat = p(1-p)[z, 1]).
    Optimism inflates firing exactly where the confidence band is wide and decays to the
    greedy rate as data accumulates; Bernoulli firing on this rate gives coverage across the
    boundary AND makes the propensity exact for the IPW weights."""
    z = (g.to(torch.float64) - fit["mu"]) / fit["sd"]
    p = torch.sigmoid(fit["a"] * z + fit["b"])
    x = torch.stack([z, torch.ones_like(z)], dim=-1)                      # [n, 2]
    quad = torch.einsum("ni,ij,nj->n", x, fit["Hinv"], x).clamp(min=0)
    s = p * (1 - p) * quad.sqrt()
    return (p + beta * s).clamp(0.0, 1.0)


def save_calibration(rstate: dict | None) -> dict | None:
    """The trigger head's calibration, packed for the checkpoint (token_train's torch.save).
    WHY this must ship: the trigger head emits a RAW logit whose
    scale is an artifact of training, so a loaded head is unthresholdable on its own — the four
    numbers (mu, sd, a, b) fitted by fit_platt are the whole map from that logit to a calibrated
    P(retrieval accepted), and until now they lived only in the trainer's in-memory rstate and
    died with the process. Plain floats / nested lists so the blob is JSON-inspectable as well
    as torch.save-clean; `n_pairs` records how many independently verified outcomes it was fit
    on (the fit's trustworthiness) and `tau` its 0.5-crossover in raw-logit units. None at cold
    start (fewer than fit_platt's min_n outcomes: there is nothing to persist yet)."""
    fit = (rstate or {}).get("fit")
    if fit is None:
        return None
    return {"mu": float(fit["mu"]), "sd": float(fit["sd"]), "a": float(fit["a"]),
            "b": float(fit["b"]), "tau": float(fit["tau"]),
            "Hinv": [[float(x) for x in row] for row in fit["Hinv"].tolist()],
            "n_pairs": len(rstate.get("pairs", ()))}


def load_calibration(ckpt) -> dict | None:
    """save_calibration's inverse: a loaded checkpoint dict (or a path to one) -> a fit dict
    platt_prob accepts, with Hinv back as a float64 tensor. None when the run saved no fit
    (cold start) or predates the key — callers must then fall back to a raw-logit threshold and
    say so, never pretend the logit is a probability."""
    ck = ckpt if isinstance(ckpt, dict) else torch.load(ckpt, map_location="cpu", weights_only=False)
    fit = ck.get("trigger_calibration")
    return None if fit is None else {**fit, "Hinv": torch.as_tensor(fit["Hinv"], dtype=torch.float64)}


def platt_prob(fit: dict, g: torch.Tensor) -> torch.Tensor:
    """Calibrated P(accept) for raw trigger logits g: sigmoid(a * (g - mu)/sd + b), float64.
    ucb_fire_rate's optimism term is deliberately absent — exploration exists to widen the
    training window's coverage, and DEPLOYMENT does not explore: it thresholds a belief, so the
    Laplace band Hinv rides along for telemetry only. Fire at p > 0.5 = the Bayes rule under
    symmetric cost (a missed retrieval and a wasted one weigh the same)."""
    return torch.sigmoid(fit["a"] * (g.to(torch.float64) - fit["mu"]) / fit["sd"] + fit["b"])


def calibrate_platt(pairs: list, min_n: int = 32) -> float:
    """0.5-rule threshold: fit Platt scaling p = sigmoid(a*z + b) on
    the independently verified outcomes (z = standardized trigger logit) and fire where
    p > 0.5 — the Bayes rule under symmetric costs (~50% precision at the boundary), replacing
    calibrate_tau's fixed precision target. Same audit window, same output semantics (a
    threshold on the raw logit, stored as rstate['tau'] either way). Returns +inf below min_n,
    for an all-negative window, or when the fitted slope is non-positive (high logits carry no
    payoff signal — stay silent and let the exploration floor keep teaching); -inf for an
    all-positive window (fire everywhere; the per-step cap bounds the spend)."""
    if len(pairs) < min_n:
        return float("inf")
    y = torch.tensor([p[1] for p in pairs], dtype=torch.float64)
    if float(y.min()) == float(y.max()):
        return float("-inf") if float(y[0]) == 1.0 else float("inf")
    g = torch.tensor([p[0] for p in pairs], dtype=torch.float64)
    mu, sd = g.mean(), g.std().clamp(min=1e-6)
    z = (g - mu) / sd
    ab = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([ab], lr=0.1)
    for _ in range(300):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(ab[0] * z + ab[1], y).backward()
        opt.step()
    a, b = float(ab[0]), float(ab[1])
    if a <= 1e-3:
        return float("inf")
    return float(mu + sd * (-b / a))


def rank_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Mann-Whitney AUC for the trigger head (epoch-level, both classes required).
    Mid-ranks for ties: equal scores share the average of their ordinal
    ranks, so tied positive/negative pairs contribute 0.5 instead of an arbitrary order."""
    pos = labels.bool()
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    s_sorted, order = scores.float().sort()
    _, inv, cnt = torch.unique(s_sorted, return_inverse=True, return_counts=True)
    mean_rank = cnt.float().cumsum(0) - (cnt.float() + 1) / 2   # mean ordinal rank per tie group
    ranks = torch.empty_like(scores, dtype=torch.float)
    ranks[order] = mean_rank[inv]
    return float((ranks[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))
