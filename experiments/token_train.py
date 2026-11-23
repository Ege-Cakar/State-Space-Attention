"""TOKEN-LEVEL selection training: the hidden arm's scorer, denied the backbone's compute.

The scorer is a TokenScorer — the SAME head structure and input set as the hidden-level arm
(per-unit CLS readout over [M residents ++ candidate ++ window], re-scored at every decision
step, resident-aware) — but fed RAW TOKEN EMBEDDINGS instead of backbone hiddens. Since scores
need no hiddens, the decision<->hidden circularity is gone: ZERO mask iterations, the mask
comes from ONE cheap head-only sweep (sequential in E, no backbone inside), and training is a
single parallel backbone forward (the two-pass STE trick is unnecessary — the scorer runs
before the backbone). Memory still stores full per-layer KV of kept chunks. --scorer-dim /
--scorer-layers set how much computation the head can spend recovering what the backbone
would have handed it for free: the compute-reuse ablation axis.

    uv run --no-sync python experiments/token_train.py --device cuda --oracle-warmup \
      --task cued_copy --context-length 768 --num-needles 2 --needle-length 4 \
      --recovery-warmup 15 --scorer-layers 2 --scorer-dim 128
"""

from __future__ import annotations

import argparse
from functools import partial
import contextlib
import copy
import itertools
import math
import random
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

from needle_task.config import DataConfig, add_data_extra_args, assoc_recall_kwargs, max_example_len, parse_range, range_max
from needle_task.data import CharTokenizer, NeedleDataset, answer_targets, collate_examples, needle_queries
from needle_task.mqar import atomic_mqar
from needle_task.ssa import apply_rope, build_ssa_model, rope_tables
from needle_task.ssa_semi import build_semi_model
from needle_task.wandb_journal import CheckpointedRun, checkpoint_training
from needle_task.resume import (EXIT_PREEMPTED, finish_preempted, install_stop_handlers, load_resume,  # noqa: F401
                                loader_gen_state, mark_done, resume_path, rng_state, save_resume,
                                set_loader_gen_state, set_rng_state, stop_requested, observe_preemption)
from needle_task.ssa_parallel import (LocalScorer, TokenScorer, batched_scorer, cat_memberships,
                                      checkpointed_batched_scorer, decide_frozen, decide_oracle,
                                      decide_random, decide_recency, decide_recency_keep0,
                                      entry_slate_scores, forward_annealed, forward_parallel,
                                      frozen_features, frozen_ste_w, reader_eval, replay, standardize_scores,
                                      ste_weights, sweep_decisions, sweep_decisions_graphed)
from needle_task.retrieval import (SET_ARCHES, RetrievalHeads, anchor_window, calibrate_platt,
                                   calibrate_tau, failure_inputs, fit_platt, nominate, position_reps,
                                   propose_plan, rank_auc, retrieval_losses, save_calibration,
                                   summary_vectors, trigger_features, ucb_fire_rate)
from needle_task.train import (Curriculum, answer_counts_gpu, causal_text_loss, fixed_stage_plan,
                               grad_noise_probe, model_config, noise_groups, num_parameters,
                               language_eval_loader, schedule_factor, stage_loaders, validate_lr_schedule,
                               validate_mkvt_curriculum_resume, validate_vt_answer_weight,
                               vt_answer_weight, vt_training_loss, wandb_context)
from needle_task.wandb_journal import preserve_rng
from needle_task.slm.recovery_diagnostics import buffer_tasks, flush_counts
from tqdm import tqdm
from grpo_train import per_example_answer_loss, oracle_keep_from_spans, make_loader
from parallel_train import (answer_attention_mass, answer_prediction_rows, candidate_features,
                            choose_device, cur_mem_gb, distill_step, evaluate, evaluate_generation,
                            mask_edit_fn, needle_locality, peak_mem_gb, recovery_credit,
                            recovery_search, warmup_loss)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="copy"); p.add_argument("--haystack", default="filler")
    p.add_argument("--train-examples", type=int, default=1000)
    p.add_argument("--context-length", default="192"); p.add_argument("--num-needles", default="1")
    p.add_argument("--needle-length", default="4"); p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--payload-vocab-size", type=int, default=10); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-layers", type=int, default=2); p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4); p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.0,
                   help="Semi reader embedding/attention/FFN dropout; scorer stays at 0")
    p.add_argument("--rope-theta", type=float, default=10_000.0)
    p.add_argument("--chunk-size", type=int, default=8); p.add_argument("--mem-chunks", type=int, default=4)
    p.add_argument("--kv-dtype", choices=["float32", "bfloat16"], default="float32")  # K/V storage precision (SSAConfig.kv_dtype)
    p.add_argument("--evict-delay", type=int, default=0,
                   help="K: an evicted chunk stays readable K more chunk steps before deletion; "
                        "live (scored) capacity becomes M-K so total readable stays <= M")
    p.add_argument("--window-chunks", type=int, default=1); p.add_argument("--ste-temp", type=float, default=1.0)
    p.add_argument("--position-mode", choices=["original", "reindex"], default="original")
    p.add_argument("--seg-bias", action=argparse.BooleanOptionalAction, default=True)  # --no-seg-bias
    # ablates the learned q.seg[slot] memory-key bias (the one read-path term a transformer lacks)
    p.add_argument("--epochs", type=int, default=60); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--stop-at-exact", type=float, default=0.0)
    p.add_argument("--stop-patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0); p.add_argument("--device", default="auto")
    p.add_argument("--locality-examples", type=int, default=64)
    p.add_argument("--generation-examples", type=int, default=128)
    p.add_argument("--lm-samples", type=int, default=0)       # lm-family: free-running samples at the end
    p.add_argument("--lm-sample-prompt", type=int, default=128)
    p.add_argument("--lm-sample-chars", type=int, default=256)
    p.add_argument("--lm-sample-temp", type=float, default=1.0)  # T_e (sampling temperature); 0 = greedy
    p.add_argument("--vt-lm-loss", type=float, default=0.0)   # lm_vt/ruler_vt: weight of the added
                                                              # text LM loss term (0 = answer-only)
    p.add_argument("--vt-answer-weight", type=float, default=1.0,
                   help="Main task-answer CE weight; language warmup, text LM, and recovery stay unchanged")
    p.add_argument("--max-head-frac", type=float, default=0.0)       # 0 disables; comparison runs use 0.30
    p.add_argument("--scorer-dim", type=int, default=128)              # head width (the ablation axis)
    p.add_argument("--scorer-layers", type=int, default=1)             # head depth (the ablation axis)
    p.add_argument("--scorer-mode", choices=["semi", "parallel"], default="semi")  # parallel DEPRECATED (2026-07-23): semi is the apex arm
    p.add_argument("--scorer-age-gain", type=float, default=0.0)   # recency prior logit: gain 1.0 =
                                                                   # exact drop-oldest at init; a FREE
                                                                   # scalar (0 = no parameter, bit-exact)
    p.add_argument("--scorer-pos-feats", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--evict-mode", choices=["learned", "recency", "recency_keep0", "random"], default="learned")
                                                                      # recency: FIFO eviction,
                                                                      # NO scorer / recovery / heads — the dumb-policy
                                                                      # baseline testing whether the backbone solves
                                                                      # the task by forwarding state under a fixed,
                                                                      # predictable schedule (coordination-by-
                                                                      # predictability). Same parallel forward as semi.
    p.add_argument("--grad-checkpoint", action="store_true")           # recompute layer internals in backward (deep models)
    p.add_argument("--read-ste", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ste-centered", action=argparse.BooleanOptionalAction, default=True)
                                                              # DEFAULT True 2026-08-03:
                                                              # the one-call advantage form P(g.v - g.out)
                                                              # matched the two-call form on accuracy in the
                                                              # noalpha_eq A/B (pooled 0.928 vs 0.927) and
                                                              # runs ~1.3x faster (one fused attention call,
                                                              # not two). NOTE (2026-08-03 audit): the two
                                                              # forms are pathwise gradients of DIFFERENT
                                                              # surrogates — two-call differentiates the
                                                              # unnormalized weighted read, centered the
                                                              # RENORMALIZED one (the same family the
                                                              # annealed warmup trains; measured gradient
                                                              # cosine 0.708, forward values bit-identical
                                                              # at w == 1). Not a variance-reduced version
                                                              # of the same estimator. Suites banked before
                                                              # this date ran the two-call default; pin
                                                              # --no-ste-centered to reproduce them.
    p.add_argument("--head-input-norm", action=argparse.BooleanOptionalAction, default=False)
                                                              # unit-RMS normalize the hidden states the
                                                              # retrieval heads consume (2026-08-03 audit:
                                                              # h is the PRE-final-norm residual, so head
                                                              # inputs carry a depth-growing, position-
                                                              # drifting scale — a candidate second cause
                                                              # of near-chance head skill). Parameter-free;
                                                              # applied at both h_r sites so every head
                                                              # path (rep, position reps, margins) sees the
                                                              # same normalized view. OFF by default: the
                                                              # banked behavior. A/B arm, not a default.
                                                              # ADVANTAGE-form read credit: the weighted read is
                                                              # renormalized, so d ste_w = P(g.v - g.out) — a
                                                              # chunk's contribution ABOVE the read's average —
                                                              # and the fused path needs ONE flex call, not two.
                                                              # Default off: every validated run used the exact
                                                              # uncentered P(g.v); flip only via the certified A/B
                                                              # (equivalence token_semi_centered arm, 2026-07-27).
                                                                      # --no-read-ste (ablation, 2026-07-24): drop the
                                                                      # read-weight STE from the training forward. Values are
                                                                      # identical (STE forward weight == 1); the scorer then
                                                                      # learns from recovery credit ONLY, and the forward takes
                                                                      # the fused flex path (the speed the STE currently costs).
                                                                      # If this ties full-STE, the custom-kernel question is moot.
    # --- ANNEALED DENSE-TO-SPARSE WARMUP (0 = feature off,
    #     and off means the hard path is untouched, not merely equivalent).
    p.add_argument("--anneal-frac", type=float, default=0.0)   # fraction of --epochs spent on the SOFT
                                                              # read: queries attend ALL prior chunks
                                                              # (ghosts included) under the additive
                                                              # log-survival bias log w = sum_e
                                                              # log(1 - lam p_c^(e)). lam=0 is full
                                                              # causal attention, (lam,tau)->(1,0+) is
                                                              # today's hard read; at the scheduled
                                                              # switch training flips to the existing
                                                              # hard code path. The scorer's only LM
                                                              # gradient during the soft phase is
                                                              # through w (it replaces the read-STE);
                                                              # recovery/credit/distill are off and
                                                              # vacancy is greedy (sample_temp 0).
    p.add_argument("--anneal-tau-min", type=float, default=0.05)      # tau anneals geometrically from
                                                              # --ste-temp to this floor across the soft
                                                              # phase (floored: contested-slate
                                                              # gradients scale as 1/tau)
    p.add_argument("--anneal-soft-eval", action="store_true")        # ALSO eval under the soft read each
    p.add_argument("--anneal-restarts", type=int, default=0)   # sawtooth teeth (0 = legacy)
    p.add_argument("--anneal-restart-epochs", type=int, default=0)  # 0 = half the soft length
    p.add_argument("--anneal-task-soft-epochs", type=int, default=0)  # short MKVT curriculum: a second soft window with a
                                                              # fresh ramp over the first N retrieval epochs (0 = off)
    p.add_argument("--anneal-gate-ratio", type=float, default=0.8)
    p.add_argument("--anneal-gate-floor", type=float, default=0.05)
    p.add_argument("--anneal-gate-patience", type=int, default=3)
    p.add_argument("--anneal-soft-cap", type=float, default=0.5)   # max soft fraction of the run
                                                              # soft epoch (val/soft_exact; one extra
                                                              # eval pass — the hard-tracks-soft
                                                              # schedule instrument). Off by default:
                                                              # val/* is always the hard eval.
    p.add_argument("--anneal-gain-max", type=float, default=1.0)      # scale on log-omega, ramped
                                                              # 1 -> this across the soft phase: makes
                                                              # ghost handicaps ENFORCE late (-4 logit
                                                              # leaks become -60 deadness) so the reader
                                                              # cannot compensate and A_c stays alive.
                                                              # 1.0 = off (the v1 pilot's behavior).
    p.add_argument("--anneal-distill-weight", type=float, default=0.0)  # 0 = feature off. The soft phase's
                                                              # SECOND scorer teacher: a listwise KL from the
                                                              # annealed read's own answer-query attention
                                                              # MASS onto every slate. The omega-GRADIENT
                                                              # channel is killable by reader compensation
                                                              # (v1: a ghost the reader learned to read
                                                              # costs nothing to evict, so A_c -> 0); mass
                                                              # is not — that same compensation RAISES the
                                                              # ghost's mass, strengthening the target.
    p.add_argument("--anneal-distill-temp", type=float, default=1.0)  # listwise target temperature:
                                                              # softmax(log(mass) / temp) over each slate
    p.add_argument("--anneal-support", action="store_true")   # progressive support hardening: log w below a
                                                              # threshold ramped -100 -> log(0.5) across the
                                                              # soft phase is masked to finfo.min — truly
                                                              # unreadable, which the gain's -60 is not — so
                                                              # the reader's arms race ends while the
                                                              # contested band above the threshold keeps soft
                                                              # weights and live gradients. log w == 0
                                                              # (window / self / pre-slate) is never masked.
    p.add_argument("--anneal-support-mode", choices=("cumulative", "step"), default="cumulative")
                                                              # WHAT the support threshold reads. cumulative
                                                              # (the pilot's anneal_ds form) thresholds the
                                                              # accumulated log w — which taxes a resident for
                                                              # the LENGTH of its residency: k modest per-slate
                                                              # factors sum below any fixed threshold while a
                                                              # briefly-slated ghost stays above it, the exact
                                                              # opposite of deployment (the alias3 chain-link
                                                              # defect, 2026-08-02). step thresholds each
                                                              # chunk's WORST single slate factor min_e
                                                              # log(1 - lam p) against log(prog/2): masked iff
                                                              # some ONE decision wanted it gone at
                                                              # lam p > 1 - prog/2, reaching p > 1/2 (majority
                                                              # drop mass = the argmin) at the switch — a hard
                                                              # eviction IS one decisive argmin, so this is
                                                              # deployment's own semantics.
    p.add_argument("--anneal-head-weight", type=float, default=0.0)   # dense SOFT-PHASE head teacher
                                                              # (2026-08-03): every batch, the annealed
                                                              # read's answer-row attention MASS over the
                                                              # GHOST set (chunks the would-be memory has
                                                              # dropped at answer time) trains the query
                                                              # head by listwise KL (temperature shared
                                                              # with --anneal-distill-temp — same teacher
                                                              # as the scorer's distillation) and the
                                                              # trigger by BCE against the row's
                                                              # ghost-mass share (a soft target in [0,1];
                                                              # no epsilon knob). The A_c channel
                                                              # (-dL/dlog w) is harvested from the same
                                                              # backward and LOGGED for agreement
                                                              # telemetry, never trained on: mass is
                                                              # compensation-proof, A_c is the killable
                                                              # channel — the scorer's own v3 resolution.
                                                              # Needs --retrieve and --anneal-frac.
    p.add_argument("--anneal-ghost-decay", type=float, default=0.0)   # 0 = FREEZE semantics (the
                                                              # verified equations: a chunk decays only
                                                              # at slates it sits in). >0 = the aging
                                                              # variant: ghosts also take a
                                                              # uniform hazard for the rounds they never
                                                              # faced, log w += age*log(1-decay).
                                                              # Score-independent, so non-differentiable.
    # --- training stabilizers; all four default OFF and are
    #     independent A/B arms against the banked baselines (flag-off is bit-exact legacy).
    p.add_argument("--detach-scorer-emb", action=argparse.BooleanOptionalAction, default=False)
                                                              # sever the scorer -> embedding leak: the
                                                              # scorer sees feats.detach(), the READER still
                                                              # gets embeddings=feats with grad. model.tok is
                                                              # TIED to the LM head, so today a weight-64
                                                              # recovery flush and the read-STE can rewrite the
                                                              # vocabulary through the scorer's INPUT. The
                                                              # scorer's own parameters keep both signals.
    p.add_argument("--split-opt", action=argparse.BooleanOptionalAction, default=False)
                                                              # two AdamWs (reader | scorer-side) with the same
                                                              # lr/betas/wd and the SAME step schedule (no
                                                              # timescale separation: the EMA-slow-scorer arm
                                                              # was evaluated and rejected). Motivation: the
                                                              # joint clip lets a weight-64 recovery flush
                                                              # spike consume the norm budget and scale down
                                                              # the backbone gradient in the same step.
    p.add_argument("--scorer-grad-clip", type=float, default=None)     # scorer-side clip; None = --grad-clip
    p.add_argument("--score-norm", action=argparse.BooleanOptionalAction, default=False)
                                                              # per-slate stop-grad standardization at score
                                                              # PRODUCTION (ssa_parallel.standardize_scores):
                                                              # argmin-invariant, so the hard policy is
                                                              # unchanged; it pins the effective temperature of
                                                              # every softmax consumer (d, STE weights, credit
                                                              # margins) instead of letting ||s|| drift.
    p.add_argument("--credit-occ-norm", action=argparse.BooleanOptionalAction, default=False)
                                                              # divide the survival credit by the accepted
                                                              # candidate's occurrence count |H_i|, so one
                                                              # verified event weighs the same at every
                                                              # curriculum stage (pairwise term untouched).
    p.add_argument("--fresh-data", action="store_true")                # resample the train set every epoch (val/test stay fixed)
    p.add_argument("--no-flex", action="store_true")                   # gather+SDPA fallback — sets the
                                                                       # module global, so it disables flex
                                                                       # for TRAINING too, not only eval
    p.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=True)
                                                                      # replay the mask sweep as ONE captured graph.
                                                                      # Default ON (CUDA only): bit-exact vs eager —
                                                                      # the sweep is argmin-only (no RNG; sampling and
                                                                      # the variable-shape flush stay eager), weights
                                                                      # are read by pointer, and capture failure falls
                                                                      # back to eager with a warning. --no-cuda-graphs
                                                                      # is the kill switch.
    # semi: resident-aware TokenScorer over [M residents ++ candidate ++ window] token embeddings
    #       (one sequential head-only sweep for the mask; backbone silent during it).
    # parallel: LocalScorer grades chunk j from chunks j-1..j+1 tokens only (learned [FIRST]/[LAST]
    #       boundary chunks at the edges) -> memory-independent scores, closed-form prefix-top-M
    #       membership, nothing sequential anywhere; bar-STE reads + margin recovery credit.
    p.add_argument("--oracle-warmup", action="store_true")
    p.add_argument("--oracle-membership", action="store_true")   # DIAGNOSTIC CEILING: force-keep the
    # labelled needle chunks for the WHOLE run, train and eval. No scorer, no recovery — it answers
    # "what does the reader score when selection is perfect?", separating a selection failure from a
    # reader/capacity one. Never a deployable arm (it reads the labels).
    p.add_argument("--recovery-warmup", type=int, default=10)
    p.add_argument("--recovery-trigger", type=float, default=0.5)
    p.add_argument("--trigger-mode", choices=["threshold", "rank"], default="threshold")
                                                              # rank (apex, 2026-08-18): stash the worst
                                                              # `cap` rows per step by answer loss, no
                                                              # absolute bar — the heads-era UCB fired a
                                                              # full budget regardless of loss scale, and
                                                              # the threshold replacement starved to
                                                              # rr=0 once train loss memorized below 0.5
    p.add_argument("--recovery-liveness-epochs", type=int, default=25)
                                                              # fail-fast guard: if recovery has been ON
                                                              # (hard phase) this many epochs with rows
                                                              # searched and ZERO ever accepted, raise —
                                                              # a starved estimator killed rounds 1+2
                                                              # silently. 0 = off
    p.add_argument("--quest-shadow", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--lr-decay", choices=["none", "cosine"], default="none")
    p.add_argument("--lr-hold-epochs", type=int, default=0)   # hold the base lr this many epochs, then run --lr-decay over the rest
                                                              # cosine: lr at epoch 1, lr*min-frac at the
                                                              # final epoch (the constant-lr final-rung
                                                              # wobble was the khopfix2 residual, 2026-08-18)
    p.add_argument("--lr-min-frac", type=float, default=0.05)
                                                              # log the training-free Quest bound's rank +
                                                              # trigger statistic against every flush's
                                                              # verified search outcomes (2026-08-16)
    p.add_argument("--recovery-accept", type=float, default=0.9)
    p.add_argument("--recovery-weight", type=float, default=64.0)     # on the per-batch-mean credit == old 1.0-on-sum at B=64
    p.add_argument("--multi-positive-recovery", action="store_true")  # credit/train heads on every verified C*, not only best
    p.add_argument("--multi-positive-heads", action="store_true")     # heads only (InfoNCE/trust/metrics); scorer credit stays single-best
    p.add_argument("--recovery-max", type=int, default=0)             # absolute event cap; 0 = auto (recovery-frac * B)
    p.add_argument("--recovery-frac", type=float, default=0.125)      # searched-events fraction of the batch (B/8 default)
    p.add_argument("--rank-weight", type=float, default=0.0)          # full-slate listwise credit on the
                                                                      # search's measured field (0 = off)
    p.add_argument("--rank-temp", type=float, default=0.1)            # TARGET temp in relative-improvement
                                                                      # units (0.1: a 10% better candidate
                                                                      # gets an e-fold sharper target);
                                                                      # student softmax uses ste-temp
    p.add_argument("--recovery-defer", type=int, default=0)           # K>0 (semi): stash triggered rows for K steps, then ONE
    p.add_argument("--recovery-language", action="store_true")       # lm_vt: also train recovery during preceding lm_text stages
    p.add_argument("--score-ema", type=float, default=0.0)            # batched, re-verified search. beta: evict on score EMA
    p.add_argument("--retrieve", action="store_true")                 # recovery v2 (semi): summary/query/trigger heads,
    p.add_argument("--retrieve-dim", type=int, default=128)           # trained by the search
    p.add_argument("--retrieve-weight", type=float, default=1.0)      # aux loss weight (heads only — inputs detached)
    p.add_argument("--retrieve-propose", type=int, default=0)         # phase 2: head proposes top-k, search verifies + fallback
    p.add_argument("--summary-source", choices=["cls", "mean", "backbone"], default="cls")
    p.add_argument("--placebo-rows", type=int, default=0)             # N random unproposed candidates per event;
                                                                      # winner must beat the best placebo too
    p.add_argument("--accept-horizon", type=int, default=0)           # nominate-mode acceptance window in TARGET
                                                                      # tokens from the failed prediction (0 = C)
    p.add_argument("--init-ckpt", default="")                         # warm start: model(+scorer+heads) from a
                                                                      # checkpoint (lm_text pretrain -> lm_vt finetune)
    p.add_argument("--head-nominate", action="store_true")            # recovery v2 final form: the trigger head
                                                                      # ASSIGNS the search budget (rank-under-budget,
                                                                      # no loss threshold); events position-anchored
    p.add_argument("--head-decide", action="store_true")              # recovery v3: the
                                                                      # precision-calibrated trigger DECIDES (fire iff
                                                                      # logit > tau, entitled to fire never); trust-
                                                                      # annealed top-1 proposals; field-null sweeps
    p.add_argument("--trigger-rule", choices=["ucb", "prob", "precision"], default="ucb")
                                                                      # ucb: fire ~
                                                                      # Bernoulli(min(1, p_hat + beta*s)) from the
                                                                      # IPW-weighted Platt fit + Laplace band —
                                                                      # exploration decays with data, no floor.
                                                                      # prob: Platt p > 0.5; precision: tau at
                                                                      # --trigger-precision. Both floor-dependent.
    p.add_argument("--ucb-beta", type=float, default=1.0)             # optimism width (s multiplier)
    p.add_argument("--ipw-clip", type=float, default=20.0)            # inverse-propensity weight cap
    p.add_argument("--trigger-precision", type=float, default=0.8)    # tau target: accept rate among audited firings
    p.add_argument("--explore-floor", type=float, default=0.05)       # fraction of rows forced through the full sweep
    p.add_argument("--explore-decay", type=float, default=1.0)        # per-epoch multiplicative decay of the floor
    p.add_argument("--audit-every", type=int, default=8)              # force one sweep event every K flushes (0 = off)
    p.add_argument("--accept-alpha", type=float, default=0.0)         # field-null false-accept rate on sweep passes
    p.add_argument("--accept-max-passing", type=float, default=0.0)   # A-guard (2026-07-24): zero a row's accepts
                                                                      # when > max(6, frac*field) candidates pass the
                                                                      # bar — diffuse improvement is broken-reader
                                                                      # noise, not a retention cause (XL collapse).
                                                                      # 0 = off (legacy bit-exact).
                                                                      # (0 = off; v3 manifests set 0.05 — the trainer
                                                                      # default keeps legacy paths bit-exact)
    p.add_argument("--corrected-weight", type=float, default=0.0)     # CANCELLED by default (2026-07-19):
                                                                      # backbone gradients from accepted events'
                                                                      # corrected memberships — prime suspect in the
                                                                      # assoc late-phase collapse (0.959@40 ->
                                                                      # 0.548@60 at cstar 0.13). >0 re-enables as an
                                                                      # ablation arm only.
    p.add_argument("--trust-ema", type=float, default=0.9)            # head-top1-agreement EMA (sweep events only)
    p.add_argument("--head-arch", choices=["v30", "v31", "v32"], default="v30")
                                                                      # v31 (2026-07-19): SetReadout
                                                                      # (per-step set mix + per-position CLS read)
                                                                      # + store-margin features into the trigger.
                                                                      # v32 (2026-07-28): the hidden mixes IN as a
                                                                      # token and the read is its own output — the
                                                                      # set becomes QUERY-dependent. C x the v31
                                                                      # mix cost (per position, not per step), so
                                                                      # pair it with --grad-checkpoint
    p.add_argument("--evict-sample-temp", type=float, default=0.0)    # >0: TRAINING
                                                                      # eviction samples the drop from
                                                                      # softmax(-scores/T) — on-policy exploration
                                                                      # of "kept it" memory states; eval stays
                                                                      # argmin. 0 = off (bit-exact legacy).
    p.add_argument("--evict-sample-decay", type=float, default=1.0)   # per-epoch multiplicative anneal of the temp
    p.add_argument("--evict-explore-budget", type=float, default=0.0)  # information-theoretic exploration:
                                                                       # expected NON-GREEDY decisions per
                                                                       # SEQUENCE at hard-phase start, annealed
                                                                       # linearly to 0 (feedback-controlled
                                                                       # temperature; overrides the decay
                                                                       # formula). 0 = off.
    p.add_argument("--evict-explore-eta", type=float, default=0.5)     # controller gain (clamped 2x/epoch)
    p.add_argument("--confirm-weight", type=float, default=0.0)       # >0: verified-
                                                                      # rejection credit — a sweep that accepted
                                                                      # NOTHING verified each candidate's eviction
                                                                      # harmless at this anchor; push the scorer's
                                                                      # confidence UP on those realized drops (the
                                                                      # bandit's missing negative reward). Sweep
                                                                      # rows only. 0 = off; suggested 2.0.
    p.add_argument("--search-rows", type=int, default=256)
    # --- DEPLOYMENT k-knob (parallel_train.infer_with_heads).
    #     Recorded in the checkpoint's args so a run carries its own deployment setting, but
    #     TRAINING NEVER READS THEM: nothing in the epoch loop or the flush touches these.
    p.add_argument("--infer-topk", type=int, default=0)       # k: 0 = pure bounded-memory SSA (the
                                                              # triangle vertex), k>=1 = spend the
                                                              # summary store for reversibility
    p.add_argument("--infer-fire-p", type=float, default=0.5)  # calibrated P(accept) to fire on
    p.add_argument("--infer-verify", action=argparse.BooleanOptionalAction, default=True)
                                                              # keep a readmission only if self-NLL
                                                              # improves (the label-free guard)
    p.add_argument("--noise-every", type=int, default=25)     # steps between gradient-noise-scale probes (0 = off)
    p.add_argument("--curriculum", action="store_true")       # length curriculum (replaces oracle warmup; label-free)
    p.add_argument("--curriculum-evict", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ladder-triggered", action="store_true")  # lm_vt t{K}p{K}: joint pair/trigger ladder
    p.add_argument("--chain-curriculum", action=argparse.BooleanOptionalAction, default=False)
                                                              # alias two-phase (2026-08-19): the
                                                              # E-ladder at chain length 1, then one
                                                              # stage per hop depth at full pairs
                                                              # E-curriculum (Curriculum.for_evictions): stages
                                                              # ladder the eviction budget E = max(T - w - M, 0)
                                                              # instead of the raw knob; implies --curriculum;
                                                              # stages gate on val/exact (acc_memory is blind to
                                                              # a FIFO-collapsed scorer on easy stages, where
                                                              # recency == relevance). DEFAULT since 2026-07-27:
                                                              # it alone took the collapse cell (cued3072 XL
                                                              # lr1e-4) from 0.00 to 0.98 with every gate earned;
                                                              # lm tasks fall back to their explicit --curriculum.
    p.add_argument("--scorer-ema-decay", type=float, default=0.0)  # >0: EMA TARGET scorer (phi-bar), the
                                                              # BEHAVIOR policy — it sweeps the actual
                                                              # membership, builds the protected counter-
                                                              # factuals, and names the victim/replacement in
                                                              # the credit; the ONLINE phi scores the recorded
                                                              # slates with grad and receives the credit (and
                                                              # the read-STE LM path trains phi against
                                                              # phi-bar's membership). Stops the reader chasing
                                                              # an eviction policy that lurches every optimizer
                                                              # step. 0 = off (bit-exact legacy).
    p.add_argument("--stage-gate", type=float, default=0.8)   # advance when the configured gate metric clears this
    p.add_argument("--stage-gate-metric", choices=["exact", "token_acc_live"], default="exact")
    p.add_argument("--stage-gate-source", choices=["legacy", "validation"], default="legacy",
                   help="validation: task stages advance on the validation answer metric for every model "
                        "(thesis 3M protocol, 2026-09-18); legacy keeps the retention-probe gate")
    p.add_argument("--attention-control", choices=["standard"], default="standard",
                   help="accepted for shared benchmark argument lists; this trainer has no attention interventions")
                                                              # exact = frozen behavior of every banked suite.
                                                              # token_acc_live: teacher-forced token accuracy over
                                                              # non-null targets — the gate for tasks where pooled
                                                              # exact is unreachable BY DESIGN (khopfull's
                                                              # k~U{0..16}: high k is exact-0 even for transformers,
                                                              # so a 0.8 exact gate degenerates the ladder into a
                                                              # forced march; diagnosed 2026-08-15).
    p.add_argument("--stage-max-epochs", type=int, default=40)  # force-advance cap per stage
                                                              # (0.8/40: the validated E-curriculum pacing;
                                                              # the old knob-curriculum ran 0.9/20)
    p.add_argument("--curriculum-mem-chunks", type=int, default=None,
                   help="compute the curriculum ladder at this NOMINAL memory size instead of "
                        "the model's (zero-eviction diagnosis arms train on the baseline's "
                        "exact data schedule)")
    p.add_argument("--stage-schedule", choices=["gated", "fixed"], default="gated")
    p.add_argument("--stage-tail", type=int, default=40)      # epochs guaranteed at the FINAL stage
                                                              # 2026-07-28 protocol audit: gated advancement plus
                                                              # early stopping ended runs WITHIN ONE benchmark cell
                                                              # at different difficulty stages after different token
                                                              # budgets -- 16/144 never reached target difficulty, so
                                                              # the cross-arm averages were averaging unlike things.
                                                              # "fixed" makes advancement deterministic instead of
                                                              # earned, giving every arm the same stage/epoch/token
                                                              # schedule: K = max(1, (epochs - stage_tail) //
                                                              # (n_stages - 1)) epochs per non-final stage, slack to
                                                              # the final stage, gates demoted to telemetry
                                                              # (train/stage_would_advance), --stop-at-exact ignored.
                                                              # The same uniform K applies to EVERY stage (lm_vt
                                                              # language phases included); --stage-gate,
                                                              # --stage-max-epochs and --language-stage-epochs are
                                                              # gated-mode-only knobs.
    p.add_argument("--train-retention-gate", action="store_true")  # gate task stages on greedy train needle-chunk recall
    p.add_argument("--stage-gate-patience", type=int, default=1)  # consecutive task-stage gate hits before advancing
    p.add_argument("--stage-probe-examples", type=int, default=128)  # train examples in the mask-only retention probe
    p.add_argument("--language-stage-epochs", type=int, default=0)  # lm_vt language cap; 0 uses stage-max-epochs
    p.add_argument("--mkvt-short-curriculum", action="store_true")  # original MKVT targets: fixed language prefix,
                                                              # capped gated retrieval rungs from 128 chars, final-stage
                                                              # floor (needle_task.train.Curriculum.for_mkvt_short)
    p.add_argument("--eval-final-task", action="store_true")  # evaluate the unchanged final task every epoch (val_target/*)
    p.add_argument("--eval-language", action="store_true")    # held-out plain-prose LM loss every epoch (val_language/*)
    p.add_argument("--search-topk", type=int, default=0)      # hybrid candidate filter (see parallel_train)
    p.add_argument("--quest-topk", type=int, default=0)       # Quest as the search PROPOSER (2026-08-24):
                                                              # rank each row's candidates by the Quest
                                                              # bound (the deployment self-heal ranking,
                                                              # shadow AUC 0.90-0.98) and search only the
                                                              # top K; --search-fallback is forced on so
                                                              # acceptance correctness is preserved — only
                                                              # the search COST changes (~5-20x fewer
                                                              # counterfactual reruns). Needs --quest-shadow.
    p.add_argument("--search-first", type=int, default=0)
    p.add_argument("--search-spread", type=int, default=0)
    p.add_argument("--search-fallback", type=int, default=1)  # filtered pass failed -> search the complement
    p.add_argument("--recovery-rescore", action="store_true")  # semi: EXACT policy re-run with c protected (embeddings
    p.add_argument("--distill-frac", type=float, default=0.0)  # are mask-free); par ignores it (frozen edit is already exact)
    p.add_argument("--no-teacher-distill", action="store_true")  # override --distill-frac: do not build/train the twin
    p.add_argument("--distill-weight", type=float, default=1.0)  # distill-frac: first frac of curriculum LENGTHS = pure warmup
    p.add_argument("--distill-temp", type=float, default=1.0)
    p.add_argument("--credit-step", choices=["evict", "rerun", "both"], default="both")
    p.add_argument("--credit-advantage", choices=["uniform", "relative"], default="relative")
    p.add_argument("--profile", action="store_true")          # per-epoch wall-clock split (sweep/score/forward/
                                                              # backward/flush/eval) with CUDA syncs at segment
                                                              # boundaries — small overhead, opt-in. Caveat: under
                                                              # --grad-checkpoint the scorer's recompute lands in
                                                              # the backward bucket.
    p.add_argument("--diagnostic-every", type=int, default=0)  # sample policy diagnostics every N optimizer steps
    p.add_argument("--diag-grads", action=argparse.BooleanOptionalAction, default=False)
                                                               # scorer GRADIENT diagnostics (separate
                                                               # autograd.grad passes): needs retain_graph,
                                                               # which the compiled flex backward's donated
                                                               # buffers forbid — CRASHES on the hard-phase
                                                               # GPU path (khopserve postmortem 2026-08-23).
                                                               # Eager/CPU debugging only.
    p.add_argument("--wandb", action="store_true"); p.add_argument("--wandb-project", default="ssa")
    p.add_argument("--wandb-entity"); p.add_argument("--wandb-name")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="offline")
    p.add_argument("--save-dir")
    p.add_argument("--ckpt-every", type=int, default=1,
                   help="Checkpoint cadence without W&B (0=off); resumable W&B saves every epoch")
    p.add_argument("--resume", choices=("auto", "never", "must"), default="auto")
    p.add_argument("--exit-after-epoch", type=int, default=0)   # TEST HOOK: behave as if killed after this epoch
    add_data_extra_args(p)
    args = p.parse_args(argv)
    if args.oracle_membership:                                # the ceiling arm IS the warmup path,
        args.oracle_warmup = True                             # held for the whole run (recovery_active
        args.distill_frac = 0.0                               # returns False), so no credit ever fires
    if args.no_teacher_distill:
        args.distill_frac = 0.0
    if args.mkvt_tokenization != 'legacy':
        raise ValueError('The MKVT tokenization ablation currently uses needle_task.train; SSA support is not implemented')
    if args.curriculum_evict and args.task in ("lm_text", "lm_vt", "ruler_vt"):
        args.curriculum_evict = False                         # E-curriculum is synthetic-only; lm suites
                                                              # opt into their curricula via --curriculum
    if args.curriculum_evict:
        args.curriculum = True                                # the E-curriculum is a curriculum shape
    return args


def _tock(timers, key, t0):
    """--profile accumulator: sync (CUDA) then bank the segment; returns a fresh t0."""
    if timers is None:
        return None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    now = time.perf_counter()
    timers[key] = timers.get(key, 0.0) + (now - t0)
    return now


def recovery_active(args, epoch, cur, distill_on, noscorer, soft=False):
    if getattr(args, "oracle_membership", False) or soft:     # the ceiling arm trains on oracle
        return False                                          # membership only; no credit path.
                                                              # soft (--anneal-frac): recovery's
                                                              # estimand is the HARD model's discrete
                                                              # counterfactual, which the soft forward
                                                              # does not evaluate — it resumes, with
                                                              # the heads, at the switch.
    on = (args.curriculum or epoch > args.recovery_warmup) and not distill_on and not noscorer
    return on and not (args.task in ("lm_vt", "ruler_vt") and cur is not None and not cur.is_task_stage
                       and not args.recovery_language)


def needle_chunk_retention(items, mem, C, w):
    """Required source chunks available to the answer through memory or the local window."""
    kept = total = complete = 0
    for i, item in enumerate(items):
        groups = {}
        for answer, start, length in needle_queries(item):
            groups.setdefault(answer, set()).update((start + off) // C for off in range(length))
        item_complete = True
        for answer, required in groups.items():
            k = min((answer - 1) // C, mem.residents.size(1) - 1)
            residents = set(mem.residents[i, k][mem.valid[k]].tolist())
            available = sum(j >= k - w or j in residents for j in required)
            kept += available; total += len(required)
            item_complete &= available == len(required)
        complete += item_complete
    return {"chunk_recall": kept / max(total, 1),
            "all_available": complete / max(len(items), 1), "required_chunks": total}


@torch.no_grad()
def train_retention_probe(dataset, model, device, examples, mask_fn):
    """Greedy train-split policy probe; computes membership only, never a backbone forward."""
    items = [dataset[i] for i in range(min(examples, len(dataset)))]
    ids = collate_examples(items, model.cfg.pad_id)["input_ids"].to(device)
    return needle_chunk_retention(items, mask_fn(ids), model.cfg.chunk_size, model.cfg.window_chunks)


@torch.no_grad()
def parameter_norm(parameters, gradients=False):
    params = list(parameters)
    xs = [p.grad for p in params if p.grad is not None] if gradients else params
    if not xs:                                                    # no grads this step: return a zero on the
        return params[0].new_zeros(()) if params else torch.zeros(())   # params' device, not a stray CPU tensor
    return torch.linalg.vector_norm(torch.stack([x.detach().norm() for x in xs]))


def scorer_gradient_diagnostics(base_loss, recovery_loss, parameters):
    """Separate scorer gradient magnitudes and alignment without touching `.grad`."""
    params = tuple(p for p in parameters if p.requires_grad)
    zero = base_loss.new_zeros(())

    def grads(loss):
        if loss is None or not loss.requires_grad:
            return (None,) * len(params)
        return torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)

    gb, gr = grads(base_loss), grads(recovery_loss)
    nb2 = sum((g.detach().square().sum() for g in gb if g is not None), zero)
    nr2 = sum((g.detach().square().sum() for g in gr if g is not None), zero)
    dot = sum((a.detach().mul(b.detach()).sum()
               for a, b in zip(gb, gr) if a is not None and b is not None), zero)
    nb, nr = nb2.sqrt(), nr2.sqrt()
    return {"grad/scorer_base": nb, "grad/scorer_recovery": nr,
            "grad/scorer_recovery_over_base": nr / nb.clamp_min(1e-12),
            "grad/scorer_base_recovery_cos": torch.where(
                (nb > 0) & (nr > 0), dot / (nb * nr), zero)}


@torch.no_grad()
def policy_diagnostics(d, ids, mem, C, sample_temp=0.0, ste_temp=1.0):
    p = d.detach().float().clamp_min(1e-12)                    # [E,B,M+1], drop probabilities
    entropy = -(p * p.log()).sum(-1)
    top = p.topk(2, dim=-1).values
    greedy = p.argmax(-1)
    chunks = ids // C
    actual = mem.decisions.T
    actual_idx = (chunks == actual[..., None]).float().argmax(-1)
    sample = torch.softmax(p.log() * ste_temp / sample_temp, -1) if sample_temp > 0 else F.one_hot(
        greedy, p.size(-1)).float()
    sample_entropy = -(sample.clamp_min(1e-12).log() * sample).sum(-1)
    return {
        "policy/drop_entropy": entropy.mean(),
        "policy/drop_entropy_norm": (entropy / math.log(p.size(-1))).mean(),
        "policy/effective_actions": entropy.exp().mean(),
        "policy/max_drop_prob": top[..., 0].mean(),
        "policy/top2_margin": (top[..., 0] - top[..., 1]).mean(),
        "policy/ste_actual_drop_prob": p.gather(-1, actual_idx[..., None]).mean(),
        "policy/sample_entropy_norm": (sample_entropy / math.log(p.size(-1))).mean(),
        "policy/sample_actual_prob": sample.gather(-1, actual_idx[..., None]).mean(),
        "policy/greedy_match": (chunks.gather(-1, greedy[..., None]).squeeze(-1) == actual).float().mean(),
        "policy/greedy_candidate_rate": (greedy == p.size(-1) - 1).float().mean(),
        "policy/actual_candidate_rate": (actual == mem.cands[:, :, -1].T).float().mean(),
    }


SCORER_TELEMETRY_KEYS = ("train/score_rms", "train/drop_entropy", "train/drop_pmax",
                         "train/margin_top2", "train/slate_tied_frac", "train/slate_saturated_frac")


@torch.no_grad()
def scorer_telemetry(scores, d, tie_rel=0.05, sat=0.99):
    """Per-slate score SCALE and drop-softmax SATURATION, summed over one step's slates.

    WHY (2026-07-28): the hard policy (argmin s) is invariant to the scale of
    s, but d = softmax(-s/tau) is NOT. The scorer can therefore inflate ||s|| without flipping a
    single eviction, driving d to a one-hot — at which point the STE read-weights and every
    credit term that reads d have vanishing gradient and learning stalls with the behavior
    frozen. These are the observables that separate "the policy sharpened" from "the scale ran
    away": score_rms (centered scale — the shift the policy ignores is removed), drop_entropy /
    drop_pmax (saturation), margin_top2 = the gap between the two SMALLEST scores (the eviction
    margin: argmin picks the victim, so this is the decision-relevant gap, not d's top-2), and
    two slate rates — near-tied (margin below `tie_rel` of the slate's own scale, i.e. the
    argmin is effectively decided by slot index order) and saturated.

    Returns SUMS over the [E, B] slates as one on-device 6-vector ordered like
    SCORER_TELEMETRY_KEYS, so the caller accumulates with no sync and divides at epoch end."""
    s = scores.detach().float().flatten(0, 1)                  # [E*B, M+1]: one slate per row
    p = d.detach().float().flatten(0, 1).clamp_min(1e-12)
    rms = (s - s.mean(-1, keepdim=True)).square().mean(-1).sqrt()
    lo = s.topk(2, dim=-1, largest=False).values               # ascending: the victim and its rival
    margin = lo[:, 1] - lo[:, 0]
    pmax = p.max(-1).values
    return torch.stack([rms.sum(), -(p * p.log()).sum(-1).sum(), pmax.sum(), margin.sum(),
                        (margin < tie_rel * rms).sum().float(), (pmax > sat).sum().float()])


def bank_means(bank):
    return {k: torch.stack(v).mean().item() for k, v in bank.items() if v}


LOGW_FLOOR = -80.0        # per-step log-survival clamp. exp(-80) is already a dead attention key, while
                          # the unclamped log1p(-lam p) -> -inf at p == 1 (reachable in fp32 once a slate
                          # margin exceeds ~1) would hand the scorer an infinite d log w / d s multiplied
                          # by a read sensitivity that has already gone to zero (the vanishing post-kill
                          # signal) — i.e. NaN, not signal.


SUPPORT_OPEN = -100.0     # the --anneal-support threshold that masks nothing: at or below the gain
                          # clamp, and exp(-100) is 0 in fp32 anyway, so the ramp starts inert.
MASS_EPS = 1e-9           # log-domain floor for the distillation target (mass sums layers x heads
                          # x answer rows, so this is ~10 orders below any real chunk's mass)


def anneal_logw(scores, mem, cfg, T, lam, tau, ghost_decay=0.0, gain=1.0, support=None,
                support_step=False):
    """Chunk-granular log survival weights [B, T, T] (query chunk t, key chunk c) for the soft read:
    log w_c^(t) = sum over slate steps e <= e(t) that contained c of log(1 - lam * p_c^(e)), with
    p^(e) = softmax(-s^(e)/tau). `scores`
    [B, E, M+1] carries grad — this is the scorer's whole LM-path teacher during the soft phase;
    `mem.cands` is token_step's sel_ids / C.

    ALIGNMENT — the same arithmetic `replay`, `mem.residents[:, t]` and `ste_weights` already use,
    pinned by test_anneal_limits case (b): decision step e runs at chunk step k_e = w + M + e and
    its survivors first appear in residents[:, k_e + 1], so step e biases query chunks
    t >= t_e = w + M + 1 + e, i.e. e(t) = t - (w + M + 1) clamped to [-1, E-1]. Query chunks before
    t_0 = w + M + 1, and key chunks no slate has scored yet (window, self, pre-fill), keep
    log w = 0 — exactly the chunks the hard read sees unweighted.

    ghost_decay > 0: the aging variant — ghosts additionally take a uniform hazard for
    every eviction round they never faced, log w += age * log(1 - decay), age = e(t) - e_evict.

    support (--anneal-support): after the gain, entries strictly below this threshold are replaced
    by finfo.min — the chunk is not taxed but ABSENT, and no content logit can buy it back.

    support_step (--anneal-support-mode step): the threshold reads each chunk's WORST single slate
    factor (a running cummin of the same scatter the cumsum consumes) instead of the accumulated
    log w — so a long-lived resident under modest hazard is never masked for its longevity, only a
    chunk some ONE decision decisively dropped. The mask ignores gain and ghost aging (a uniform
    hazard is not a decision); never-scored chunks keep worst = 0 and are exempt automatically."""
    B, E, dev = mem.cands.size(0), mem.E, mem.cands.device
    if E == 0:
        return scores.new_zeros(B, T, T)
    # The survival clamp needs FP32 precision; CUDA autocast also promotes log1p.
    scores = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
    e_of_t = (torch.arange(T, device=dev) - (cfg.window_chunks + cfg.mem_chunks + 1)).clamp(-1, E - 1)
    # cap the ARGUMENT, not just the output: at lam=1 a saturated slate gives p=1.0 exactly in
    # fp32, log1p(-1) = -inf, and clamping the -inf forward still yields 0*inf = NaN in the
    # clamp's backward (the anneal-pilot crash, 2026-08-01: NaN'd scorer -> multinomial assert)
    f = torch.log1p(-(lam * torch.softmax(-scores / tau, dim=-1)).clamp(max=1 - 1e-6)) \
        .clamp_min(LOGW_FLOOR)
    step = scores.new_zeros(B, E, T).scatter(2, mem.cands, f)         # step e's factor, by chunk id
    logw = torch.cat([step.new_zeros(B, 1, T), step.cumsum(1)], 1)[:, e_of_t + 1]
    if ghost_decay > 0:
        ev = mem.decisions.new_full((B, T), E)                        # eviction step per chunk (E = alive)
        ev.scatter_(1, mem.decisions, torch.arange(E, device=dev).expand(B, E))
        logw = logw + (e_of_t[None, :, None] - ev[:, None, :]).clamp(min=0) * math.log1p(-ghost_decay)
    # gain: the pilot's failure mode (2026-08-01) was ghosts at omega~0.02 = a -4 logit handicap
    # that content attention reads straight through — soft_exact 0.94 vs hard 0.17, scorer stuck
    # at FIFO because a readable ghost costs nothing to evict (A_c ~ 0). Scaling log w makes late
    # -4s into real deadness (-60+) so membership matters and the scorer's gradient stays alive.
    logw = (logw * gain).clamp_min(-100.0) if gain != 1.0 else logw
    if support is None:
        return logw
    if support_step:
        worst = torch.cat([step.new_zeros(B, 1, T), step.cummin(1).values], 1)[:, e_of_t + 1]
        return logw.masked_fill(worst < support, torch.finfo(logw.dtype).min)
    # progressive support hardening: masked entries are exactly dead (and take no gradient), while
    # the contested band above the threshold keeps its soft weights. The log w == 0 exemption is
    # the window / self / not-yet-scored chunks, which no slate has taxed.
    return logw.masked_fill((logw < support) & (logw != 0), torch.finfo(logw.dtype).min)


@torch.no_grad()
def anneal_omega_stats(logw, mem, cfg):
    """Mean survival weight on the chunks memory holds vs on the ghosts it dropped (window and self
    chunks carry log w = 0 by construction and belong to neither)."""
    B, T, _ = logw.shape
    idx = torch.where(mem.valid[None].expand(B, T, cfg.mem_chunks), mem.residents, T)   # T = scratch col
    res = logw.new_zeros(B, T, T + 1, dtype=torch.bool).scatter_(2, idx, True)[:, :, :T]
    tc = torch.arange(T, device=logw.device)
    ghost = (tc[None, None, :] < tc[None, :, None] - cfg.window_chunks) & ~res
    om = logw.exp()
    return ((om * res).sum() / res.sum().clamp(min=1),
            (om * ghost).sum() / ghost.sum().clamp(min=1))


@torch.no_grad()
def annealed_attention_mass(model, ids, amask, logw, membership=None):
    """Per-chunk attention mass [B, T] from the ANSWER-PREDICTING query rows, read off the TRAINING
    model under its own annealed bias (no twin — the teacher is the student's current read).

    Method is parallel_train.answer_attention_mass: pre-hooks capture every layer's attention input
    during ONE no_grad forward, then q/k are recomputed for the rows answer_position-1 only, so no
    LxL matrix is ever built and the teacher never sees the answer token it supervises. The
    difference is the forward and the scores: this runs forward_annealed(logw), and each recomputed
    row score gets that row's chunk-level log-omega bias logw[b, row // C, key // C] added INSIDE
    the softmax — exactly the term the read itself applies — so the mass describes the read the
    model actually trains under at this (lam, tau, ghost_decay, gain, support).
    With reader dropout, this is pre-probability-dropout mass from an independently sampled
    training forward. This existing auxiliary teacher is separate from dropout-off recovery.

    Mass at and after the first prediction row's chunk is zeroed (only past context is retainable),
    the same convention as the twin distillation."""
    cfg = model.cfg
    B, C, H = ids.size(0), cfg.chunk_size, cfg.n_heads
    Dh, dev = cfg.d_model // H, ids.device
    T = logw.size(1); Lp = T * C                                # the read's padded length
    rows, row_valid = answer_prediction_rows(amask)             # [B, A] causal rows, padded
    if not bool((rows[:, 0] // C).any()):                       # every chunk would be zeroed below
        return logw.new_zeros(B, T)
    xs = []
    hooks = [blk.attn.qkv.register_forward_pre_hook(lambda mod, a: xs.append(a[0]))
             for blk in model.blocks]                           # forward_annealed calls qkv directly
    try:
        forward_annealed(model, ids, logw, membership=membership)
    finally:
        for hk in hooks:
            hk.remove()
    assert len(xs) == len(model.blocks), "the pre-hook must capture every layer's attention input"
    A = rows.size(1)
    key_idx = torch.arange(Lp, device=dev)
    cos, sin = rope_tables(key_idx, Dh, cfg.rope_theta, xs[0].dtype)   # original positions, as the read
    bias = logw.gather(1, (rows // C)[:, :, None].expand(B, A, T)) \
               .repeat_interleave(C, 2)[:, None]                       # [B, 1, A, Lp]
    mass = logw.new_zeros(B, T)
    for blk, x in zip(model.blocks, xs):
        q, k, _ = blk.attn.qkv(x).view(B, Lp, 3, H, Dh).permute(2, 0, 3, 1, 4)
        k, = blk.attn.storage(k)                                        # stored-precision keys
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        qa = q.gather(2, rows[:, None, :, None].expand(B, H, A, Dh))
        read_bias = bias
        if membership is not None and cfg.seg_bias:
            chunks = rows // C
            residents = membership.residents.gather(1, chunks[:, :, None].expand(B, A, cfg.mem_chunks))
            live = membership.valid[chunks] & residents.ge(0)
            slot = torch.einsum('bhad,mhd->bham', qa, model.seg.view(-1, H, Dh)) / Dh**.5
            slot = slot.masked_fill(~live[:, None], 0)
            indices = residents.clamp_min(0)[:, None].expand(B, H, A, cfg.mem_chunks)
            resident_bias = slot.new_zeros(B, H, A, T).scatter_add(-1, indices, slot)
            read_bias = bias + resident_bias.repeat_interleave(C, -1)
        logit = (qa @ k.transpose(-1, -2) / Dh ** 0.5 + read_bias) \
            .masked_fill(key_idx[None, None, None] > rows[:, None, :, None], float("-inf"))
        probs = (logit.softmax(-1) * row_valid[:, None, :, None]).sum((1, 2))          # [B, Lp]
        mass += probs.view(B, T, C).sum(-1)
    return mass.masked_fill(torch.arange(T, device=dev)[None] >= (rows[:, :1] // C), 0.0)


def anneal_distill_loss(scores, mem, mass, temp):
    """Listwise mass -> scorer distillation, the soft phase's second teacher. For slate step e the
    target is softmax(log(mass[cands_e] + eps) / temp) and the loss is KL(target || softmax(s_e)),
    averaged over steps and batch. `scores` [B, E, M+1] carries grad (the student); `mass` [B, T] is
    a no_grad teacher. Orientation is the codebase's: a HIGH score keeps a chunk, so mass pushes
    scores UP — the same direction as parallel_train.distill_step's twin target."""
    tgt = torch.softmax((mass.gather(1, mem.cands.flatten(1)).view(mem.cands.shape) + MASS_EPS).log()
                        / temp, -1)
    return F.kl_div(torch.log_softmax(scores, -1).flatten(0, 1), tgt.flatten(0, 1),
                    reduction="batchmean")


def anneal_head_losses(rheads, store, rep, mass, mem, amask, C, w, temp):
    """Dense soft-phase head teacher (--anneal-head-weight, MASS channel
    primary). Per row, the GHOST set is every chunk strictly
    before the answer chunk's window that the would-be memory has dropped — the
    anneal_omega_stats convention, taken at the first predicting row's chunk. The query head
    takes a listwise KL onto softmax(log(mass)/temp) over that set (the same teacher, same
    temperature, as the scorer's distillation), and the trigger takes a BCE whose SOFT target is
    the row's ghost-mass share: 'how much does this answer lean on evicted content' is exactly
    'would this row break if we went hard now'. The trigger reads a DETACHED rep so an easier
    objective cannot pull the store projection the listwise teacher is training (2026-08-03
    audit, severity 4). Rows without ghost mass skip the KL; their share ~ 0 still trains the
    trigger. Returns (kl, bce, ghost[B, T])."""
    B, T = mass.shape
    dev = mass.device
    rows, _ = answer_prediction_rows(amask)
    kstar = (rows[:, 0] // C).clamp(max=T - 1)
    idx = torch.where(mem.valid[kstar], mem.residents[torch.arange(B, device=dev), kstar], T)
    res = torch.zeros(B, T + 1, dtype=torch.bool, device=dev).scatter_(1, idx, True)[:, :T]
    ghost = (torch.arange(T, device=dev)[None] < (kstar - w)[:, None]) & ~res
    mg = mass * ghost
    sc = rheads.scores(store, rep)                             # [B, T], grads to the heads only
    row_kl = ghost.any(-1) & (mg.sum(-1) > 0)
    kl = sc.new_zeros(())
    if bool(row_kl.any()):                                     # -1e9 (finite) keeps xlogy exact
        tgt = torch.softmax(((mass + MASS_EPS).log() / temp).masked_fill(~ghost, -1e9), -1)
        stu = torch.log_softmax(sc.masked_fill(~ghost, -1e9), -1)
        kl = F.kl_div(stu[row_kl], tgt[row_kl], reduction="batchmean")
    share = (mg.sum(-1) / mass.sum(-1).clamp(min=MASS_EPS)).clamp(max=1.0)
    row_tr = mass.sum(-1) > 0
    bce = sc.new_zeros(())
    if bool(row_tr.any()):
        trig_in = rep.detach()
        if rheads.arch in SET_ARCHES:
            # v31/v32 triggers take [rep ; 2 store margins] (retrieval.trigger_features). The
            # 2026-08-03 audit P0: passing the bare rep crashes on a width mismatch at the
            # first soft batch. Mirror store_margins at the ROW's answer chunk — the same
            # anchor as the ghost set and the share — with the empty-set-reads-0 convention,
            # under no_grad (the trigger consumes retrievability as a given feature).
            with torch.no_grad():
                u = rheads.query(trig_in)
                scm = torch.einsum("bd,btd->bt", u, store) / u.size(-1) ** 0.5
                be = scm.masked_fill(~ghost, float("-inf")).amax(-1)
                br = scm.masked_fill(~res, float("-inf")).amax(-1)
                zero = torch.zeros_like(be)
                trig_in = torch.cat([trig_in,
                                     torch.stack([torch.where(be.isinf(), zero, be),
                                                  torch.where(br.isinf(), zero, br)], -1)], -1)
        bce = F.binary_cross_entropy_with_logits(
            rheads.trigger(trig_in).squeeze(-1)[row_tr], share[row_tr])
    return kl, bce, ghost


def token_step(model, scorer, ids, grad_checkpoint=False, graph_cache=None, want_h=False,
               sample_temp=0.0, timers=None, return_scores=False, backbone_grad=True,
               read_ste=True, ste_centered=False, detach_scorer_emb=False, scorer_target=None,
               return_behavior=False, anneal=None, anneal_grab=None, preserve_soft_bias=False):
    """Mask from one head-only sweep on raw token embeddings, then the STE-weighted forward.
    Returns (logits, mem, sel_d, sel_ids) matching training_pass's contract; with want_h,
    additionally (feats, h) for the retrieval heads (chunk token embeddings + final hiddens —
    both computed anyway; h ride-along costs nothing). `graph_cache` (a dict, CUDA only):
    replay the whole sweep as one captured CUDA graph — the sweep is launch-bound (~35
    kernels x E steps), and one replay call replaces them all.
    backbone_grad=False (the recovery flush): the caller consumes logits/h DETACHED only — the
    sole grad path recovery uses is scores -> credit (scorer, and the tok embeddings unless
    detach_scorer_emb), so the backbone forward runs no-grad and WITHOUT ste_w. Value-identical
    (the STE forward weight is exactly 1) and gradient-exact (no loss reads these logits), and
    dropping ste_w lets the forward take the fused flex/SDPA kernel instead of materializing
    attention.
    When reader dropout is enabled, backbone_grad=False also disables it for this measurement;
    the scorer replay still carries gradients. Its logits are then evaluation-reader logits,
    not the stochastic logits of the main training pass.
    read_ste=False (the --no-read-ste ablation): same value-identical ste_w=None forward but
    WITH grad — the scorer's LM-path gradient is deliberately severed (recovery credit remains
    its only teacher). Since 2026-07-27 the STE forward is fused too (forward_parallel's
    two-call logsumexp identity), so this arm is a gradient ablation, not a speed knob.
    detach_scorer_emb=True (--detach-scorer-emb): the SCORER eats feats.detach(), so neither the
    read-STE nor the weight-64 recovery credit can rewrite the TIED vocabulary embedding through
    the scorer's INPUT; the reader still gets `embeddings=feats` with grad (the LM loss keeps
    training model.tok) and the scorer's own parameters still receive both signals.
    cfg.score_norm (--score-norm): the produced slates are standardized here as well as inside
    the sweep, so d, the STE weights, sel_scores (all recovery-credit terms and victim rankings)
    and the telemetry consume the SAME s~.
    scorer_target (--scorer-ema-decay): the EMA target phi-bar is the BEHAVIOR policy — the
    sweep (membership) runs on it (the captured CUDA-graph module is then the target; its
    in-place lerp_ updates are seen by replay), while `scores`/`d` (grad, read-STE, credit)
    stay on the ONLINE scorer. return_behavior=True additionally returns sel_d_beh — the
    no-grad softmax of the TARGET's scores on the same slates — after sel_scores (None when
    scorer_target is None), for the credit's victim ranking downstream.
    anneal=(lam, tau, ghost_decay, gain, support, support_step) (--anneal-frac, the soft phase): the read becomes
    forward_annealed over ALL prior chunks under the anneal_logw survival bias instead of the
    hard masked read, and no ste_w is built — the LM loss now differentiates the scores through
    omega, which is exactly what the read-STE stood in for. BOOKKEEPING IS UNCHANGED: the same
    sweep, real M+1 slates, the victim still leaves its slot (callers force sample_temp 0)."""
    cfg = model.cfg
    fwd_ctx = contextlib.nullcontext if backbone_grad else torch.no_grad
    eval_ctx = contextlib.nullcontext if backbone_grad else partial(reader_eval, model)
    t0 = time.perf_counter() if timers is not None else None
    feats = frozen_features(model, ids, "tokens")            # [B, T, C, d]; the READER path keeps grad into
    feats_s = feats.detach() if detach_scorer_emb else feats  # model.tok, the SCORER's view may be severed
    T = feats.size(1)

    def read(m, scores, ste_w=None):                          # the phase's read: hard mask, or the
        if anneal is None:                                    # annealed dense bias over all chunks
            return forward_parallel(model, ids, m, ste_w=ste_w, ste_centered=ste_centered,
                                    grad_checkpoint=grad_checkpoint, return_h=want_h,
                                    embeddings=feats.flatten(1, 2))
        logw = (anneal_logw(scores, m, cfg, T, *anneal) if scores is not None
                else feats.new_zeros(ids.size(0), T, T))
        if anneal_grab is not None and logw.requires_grad:    # A_c harvest: after the caller's
            logw.retain_grad()                                # backward, -logw.grad summed over
            anneal_grab["logw"] = logw                        # query chunks IS the keep-advantage
        return forward_annealed(model, ids, logw, grad_checkpoint=grad_checkpoint,
                                return_h=want_h, embeddings=feats.flatten(1, 2),
                                membership=m if preserve_soft_bias else None)

    behavior = scorer_target if scorer_target is not None else scorer   # the policy that ACTS
    with torch.no_grad():                                               # hard decisions carry no grad anyway
        if graph_cache is not None and feats.is_cuda and sample_temp == 0:
            mem = sweep_decisions_graphed(behavior, feats.detach(), T, cfg, graph_cache)
        else:                                                 # sampling bypasses the graph cache: a captured
            mem = sweep_decisions(behavior, feats, T, cfg,    # graph would replay identical random draws
                                  sample_temp=sample_temp)
    t0 = _tock(timers, "sweep", t0)
    if mem.E == 0:
        with fwd_ctx(), eval_ctx():
            out = read(mem, None)                             # nothing evicted: log w == 0, so the
                                                              # annealed read IS the hard read here
        _tock(timers, "forward", t0 if t0 is not None else time.perf_counter())
        logits, h = out if want_h else (out, None)
        z = logits.new_zeros(0, ids.size(0), cfg.mem_chunks + 1)
        sel = logits, mem, z, z.long()
        if return_scores:
            sel += (z,)
        if return_behavior:
            sel += (None if scorer_target is None else z,)
        return sel + (feats, h) if want_h else sel
    # grad -> scorer (+ tok embeddings unless severed); checkpointing recomputes the B*E scorer
    # instances in bounded E-slices. Score modes 'entry'/'chunk' read lifelong entry scores.
    batched = checkpointed_batched_scorer if grad_checkpoint else batched_scorer
    scores = (batched(scorer, feats_s, mem, cfg) if getattr(scorer, "mode", "rescore") == "rescore"
              else entry_slate_scores(scorer, feats_s, mem, cfg, batched))
    if cfg.score_norm:                                       # standardize at PRODUCTION: one s~ for d, the
        scores = standardize_scores(scores)                  # STE weights, the credit and the telemetry
    t0 = _tock(timers, "score", t0)
    d = torch.softmax(-scores / cfg.ste_temp, dim=-1)
    d_beh = None
    if scorer_target is not None and return_behavior:                  # the behavior policy's own view of
        with torch.no_grad():                                           # the recorded slates (measurement)
            s_beh = batched_scorer(scorer_target, feats_s, mem, cfg)     # same normalization as the online
            d_beh = torch.softmax(-(standardize_scores(s_beh) if cfg.score_norm    # scores: the two policies'
                                    else s_beh) / cfg.ste_temp, dim=-1)  # softmaxes must share a scale
    with fwd_ctx(), eval_ctx():
        out = read(mem, scores, ste_weights(d, mem, cfg, T) if backbone_grad and read_ste else None)
    _tock(timers, "forward", t0)
    logits, h = out if want_h else (out, None)
    sel = (logits, mem, d.permute(1, 0, 2), (mem.cands * cfg.chunk_size).permute(1, 0, 2))
    if return_scores:
        sel += (scores.permute(1, 0, 2),)
    if return_behavior:
        sel += (d_beh.permute(1, 0, 2) if d_beh is not None else None,)
    return sel + (feats, h) if want_h else sel


def token_mask_fn(model, scorer, ids):
    with torch.no_grad():
        feats = frozen_features(model, ids, "tokens")
        return sweep_decisions(scorer, feats, feats.size(1), model.cfg)


class SawtoothAnneal:
    """Sawtooth annealed warmup (2026-08-26). The initial ramp runs epochs
    1..S exactly as before. At each handover to hard reads a label-free gate is checked:
    if the soft read never learned the task (last val/soft_exact < floor) a restart fires
    on the FIRST hard epoch; otherwise, if after `patience` hard epochs the hard read holds
    less than `ratio` of the last soft exact, it fires then. A restart re-enters the soft
    read at the ramp MIDPOINT (progress 0.5 -> lambda 0.5, tau at its geometric midpoint)
    and decays to hard over `restart_epochs`. Teeth stop at `max_restarts` or when total
    soft epochs would exceed soft_cap x epochs (default: half the run). Relaxing the read
    is always safe (ghosts return handicapped); only tightening needs a schedule — hence
    the hard jump up and the ramp down. restarts=0 reproduces the legacy schedule
    bit-exactly (progress = epoch/S on the single initial segment)."""

    def __init__(self, soft_epochs, epochs, restarts=0, restart_epochs=0,
                 ratio=0.8, floor=0.05, patience=3, soft_cap=0.5, task_soft=None):
        self.S = soft_epochs
        self.segments = [(1, soft_epochs)] if soft_epochs else []
        # task_soft = (lo, hi): a second soft window with a FRESH ramp (progress 0 -> 1 across it), e.g.
        # the first retrieval epochs after a long language phase (--anneal-task-soft-epochs).
        self.fresh = set()
        if task_soft is not None:
            self.fresh.add(len(self.segments)); self.segments.append(tuple(task_soft))
        self.restarts_left = restarts
        self.R = restart_epochs or max(soft_epochs // 2, 4)
        self.ratio, self.floor, self.patience = ratio, floor, patience
        self.soft_budget = int(soft_cap * epochs)
        self.soft_seen = 0                        # soft epochs consumed so far
        self.teeth = 0
        self.last_soft = None
        self.hard_seen = []                       # hard exacts since the last handover
        self.gate_open = bool(soft_epochs)        # a handover we have not yet judged

    def point(self, epoch):
        """Progress in (0, 1] when `epoch` is soft (legacy: epoch/S on the first segment;
        teeth: 0.5 -> 1 across the tooth), else None. Also counts soft epochs."""
        for i, (lo, hi) in enumerate(self.segments):
            if lo <= epoch <= hi:
                self.soft_seen += 1
                if i == 0:
                    return min(epoch / self.S, 1.0)
                if i in self.fresh:                       # task-stage window: full ramp again
                    return (epoch - lo + 1) / (hi - lo + 1)
                return 0.5 + 0.5 * (epoch - lo + 1) / (hi - lo + 1)
        return None

    def observe(self, epoch, soft_exact, hard_exact):
        """Call once per epoch AFTER metrics. Returns the new (lo, hi) tooth if one fires."""
        if any(lo <= epoch <= hi for lo, hi in self.segments):
            if soft_exact is not None:
                self.last_soft = soft_exact
            self.gate_open, self.hard_seen = True, []
            return None
        if not self.gate_open or not self.restarts_left or self.last_soft is None:
            return None
        self.hard_seen.append(hard_exact)
        starved = self.last_soft < self.floor
        dropped = (len(self.hard_seen) >= self.patience
                   and max(self.hard_seen) < self.ratio * self.last_soft)
        if not (starved or dropped):
            if len(self.hard_seen) >= self.patience:
                self.gate_open = False            # judged safe; no tooth for this handover
            return None
        if self.soft_seen + self.R > self.soft_budget:
            self.gate_open = False                # would exceed the soft cap
            return None
        tooth = (epoch + 1, epoch + self.R)
        self.segments.append(tooth)
        self.teeth += 1
        self.restarts_left -= 1
        self.gate_open = False
        return tooth



@torch.no_grad()
def evaluate_annealed(model, scorer, loader, device, anneal, *, return_metrics=False):
    """Soft exact, per-answer accuracy and loss under the current (lambda, tau). val/* stays
    the HARD eval throughout the anneal (the GCG discipline: hard-argmax evaluation is the only
    admissible evidence of transfer), so the gap between the two is the measured cost of the
    switch and the anneal's clock."""
    model.eval()
    exact = count = correct = tokens = batches = 0
    total_loss = 0.0
    for batch in loader:
        ids = batch["input_ids"].to(device); amask = batch["answer_mask"].to(device)
        targets = answer_targets(batch, ids)
        logits = token_step(model, scorer, ids, anneal=anneal)[0]
        preds, tgt, m = logits[:, :-1].argmax(-1), targets[:, 1:], amask[:, 1:]
        exact += sum(bool(torch.equal(preds[i][m[i]], tgt[i][m[i]])) for i in range(len(preds)))
        count += len(preds)
        if return_metrics:
            correct += int(((preds == tgt) & m).sum())
            tokens += int(m.sum())
            total_loss += float(F.cross_entropy(logits[:, :-1][m], tgt[m]))
            batches += 1
    model.train()
    metrics = {"val/soft_exact": exact / max(count, 1),
               "val/soft_token_acc": correct / max(tokens, 1),
               "val/soft_loss": total_loss / max(batches, 1)}
    return metrics if return_metrics else metrics["val/soft_exact"]


def recency_step(model, ids, keep0=False):
    """Recency baseline: a FIXED FIFO membership (drop-oldest, no scorer), then one parallel
    forward — the SAME forward path as the semi arm, minus any selection. `keep0` = the
    recency_keep0 arm (drop-oldest that never evicts chunk 0). Returns (logits, mem)."""
    C = model.cfg.chunk_size
    T = (ids.size(1) + C - 1) // C
    dec = (decide_recency_keep0 if keep0 else decide_recency)(C)
    mem = replay(ids.size(0), T, model.cfg, ids.device, dec)
    return forward_parallel(model, ids, mem), mem


def recency_mask_fn(model, ids, keep0=False):
    C = model.cfg.chunk_size
    T = (ids.size(1) + C - 1) // C
    dec = (decide_recency_keep0 if keep0 else decide_recency)(C)
    return replay(ids.size(0), T, model.cfg, ids.device, dec)


def random_step(model, ids):
    """Random-eviction floor control: uniform choice over the slate at every eviction step, then
    the same parallel forward as every other arm. Scorer inert, recovery off — recency's sibling."""
    C = model.cfg.chunk_size
    T = (ids.size(1) + C - 1) // C
    mem = replay(ids.size(0), T, model.cfg, ids.device, decide_random())
    return forward_parallel(model, ids, mem), mem


def random_mask_fn(model, ids):
    C = model.cfg.chunk_size
    T = (ids.size(1) + C - 1) // C
    return replay(ids.size(0), T, model.cfg, ids.device, decide_random())


def recency_overlap(model, dataset, device, examples, mask_fn):
    """FIFO diagnostic (needs no needle labels, so it works on plain lm_text). Is the learned scorer
    just a recency window? `recency_overlap` = mean fraction of the learned resident set that a
    drop-oldest FIFO would ALSO hold, over full-memory positions: 1.0 => pure recency (the scorer
    learned nothing beyond drop-oldest); < 1.0 => it retains chunks FIFO would have evicted, i.e.
    genuine content-based selection. `oldest_evict_frac` = fraction of the learned eviction decisions
    that drop the oldest resident (exactly what FIFO always does). Greedy policy (mask_fn is the
    deployment membership, not the sampled one)."""
    n = min(examples, len(dataset))
    if n < 1:
        return {}
    with torch.no_grad():
        ids = collate_examples([dataset[i] for i in range(n)], pad_id=model.cfg.pad_id)["input_ids"].to(device)
        learned, fifo = mask_fn(ids), recency_mask_fn(model, ids)
    M, out = model.cfg.mem_chunks, {}
    full = learned.valid.all(-1)                                   # [T] positions with all M slots filled
    if full.any():
        lr, fr = learned.residents[:, full], fifo.residents[:, full]        # [B, Tf, M] chunk ids
        out["recency_overlap"] = (lr.unsqueeze(-1) == fr.unsqueeze(-2)).any(-1).float().mean().item()
    if learned.E > 0:                                              # eviction steps have a full memory (no -1 slots)
        oldest = learned.cands[:, :, :-1].min(-1).values           # smallest chunk id among residents = oldest
                                                                   # (:-1 excludes the candidate; resident width
                                                                   # is the LIVE capacity under --evict-delay)
        out["oldest_evict_frac"] = (learned.decisions == oldest).float().mean().item()
    return out


def recovery_item(ids, amask, spans, flags=None, target_ids=None):
    """Keep legacy buffer tuples unchanged; independent targets travel with their inputs."""
    item = (ids, amask, spans)
    if flags is not None or target_ids is not None:
        item += (flags if flags is not None else torch.zeros(ids.size(0), dtype=torch.bool),)
    return item if target_ids is None else (*item, target_ids)


def stash_recovery(buf, ids, amask, spans, per_ex, args, target_ids=None):
    """Deferred recovery, per-step half: bank this step's worst triggered rows (same per-step
    event budget as immediate mode) for the next flush. Returns n_fired for the rr metric."""
    fired = (per_ex > args.recovery_trigger).nonzero().flatten()
    cap = args.recovery_max or max(1, int(ids.size(0) * args.recovery_frac))
    if getattr(args, "trigger_mode", "threshold") == "rank":
        rows = per_ex.argsort(descending=True)[:cap]          # worst cap rows, threshold-free;
        buf.append(recovery_item(ids[rows], amask[rows], [spans[i] for i in rows.tolist()],
                                 target_ids=None if target_ids is None else target_ids[rows]))
        return int(fired.numel())                             # rr keeps its above-0.5 meaning
    if fired.numel():
        rows = fired[per_ex[fired].argsort(descending=True)[:cap]]
        buf.append(recovery_item(ids[rows], amask[rows], [spans[i] for i in rows.tolist()],
                                 target_ids=None if target_ids is None else target_ids[rows]))
    return int(fired.numel())


def _accepted_row_weights(accepted, device):
    counts = {}
    for b, _, _ in accepted:
        counts[b] = counts.get(b, 0) + 1
    return torch.tensor([1 / counts[b] for b, _, _ in accepted], device=device)


def flush_recovery(model, scorer, buf, args, C, device, norm_n, rescore=None, rheads=None, rstate=None,
                   sample_temp=0.0, scorer_target=None, quest_acc=None):
    """Deferred recovery, flush half: ONE batched counterfactual search over every stashed row.
    Re-runs the CURRENT policy on the buffer (fresh mask, fresh differentiable scores), so
    headless recovery anchors each banked row at its current worst answer position and
    searches it under position-local acceptance; the global trigger is not re-applied. Eager sweep
    (no graph cache: the buffer's shape varies per flush) and backbone_grad=False (this
    token_step is pure measurement: logits/h are consumed detached everywhere below, credit's
    gradient lives in the scorer replay); recovery_max is lifted to the buffer size so the
    whole banked per-step budget is searched. `norm_n` averages credit over examples in the
    window. Credit fires only at flushes while the main loss steps every batch. For fixed
    event gradients, cumulative credit scales inversely with the interval.
    With `rheads` (recovery v2): the head proposes/orders candidates when
    --retrieve-propose > 0, and every verified event trains the heads (search-as-teacher).
    With --head-decide (recovery v3): per-row regimes — explore-
    flagged rows and a (1 - trust) coin of the rest take the FULL sweep judged by the
    field-null bar (no placebos: they'd be a subset of the searched set); the rest verify the
    head's top-1 against equal-footing placebos. Sweep outcomes update `rstate` (trust EMA +
    tau calibration) — only they are head-independent. Accepted events additionally train the
    backbone on the CORRECTED membership (C* protected, with grad, backbone-only).
    With `scorer_target` (--scorer-ema-decay): the EMA target is the BEHAVIOR policy — it
    sweeps the membership and supplies sel_d_beh (victim ranking / counterfactual edits /
    realized-drop bookkeeping); every grad-carrying push stays on the ONLINE scorer's tensors.
    Returns (L_rec, L_corrected, n_recovered, sum_reduction, n_true, n_buffered,
    n_still_failing, L_heads, head_metrics_or_None)."""
    diagnostic_tasks = buffer_tasks(buf)
    Lmax = max(r[0].size(1) for r in buf)                     # steps collate to their own max length;
    def rp(ts, v):                                            # right-pad to the buffer max (same
        return torch.cat([torch.cat([t, t.new_full((t.size(0), Lmax - t.size(1)), v)], 1)   # semantics
                          for t in ts])                       # as normal within-batch padding)
    ids = rp([r[0] for r in buf], model.cfg.pad_id); amask = rp([r[1] for r in buf], False)
    label_ids = (rp([r[4] if len(r) > 4 else r[0] for r in buf], model.cfg.pad_id)
                 if any(len(r) > 4 for r in buf) else None)
    targets = ids if label_ids is None else label_ids
    spans = [s for r in buf for s in r[2]]
    explore = torch.cat([r[3] if len(r) > 3 else torch.zeros(r[0].size(0), dtype=torch.bool)
                         for r in buf])
    buf.clear()
    decide = getattr(args, "head_decide", False)
    det_emb = getattr(args, "detach_scorer_emb", False)        # the flush IS the weight-64 credit path,
    ev = pf = sweep = None                                    # so it carries the flag too
    anchors = None
    if rheads is not None:
        logits, mem, sel_d, sel_ids, sel_scores, sel_d_beh, feats_r, h_r = token_step(
            model, scorer, ids, args.grad_checkpoint, want_h=True,
            sample_temp=sample_temp, return_scores=True, backbone_grad=False,
            detach_scorer_emb=det_emb, scorer_target=scorer_target, return_behavior=True)
        if getattr(args, "head_input_norm", False):            # unit-RMS view for every head path
            h_r = h_r / h_r.norm(dim=-1, keepdim=True).clamp_min(1e-6) * h_r.size(-1) ** 0.5
        store = rheads.summaries(summary_vectors(args.summary_source, scorer, feats_r, h_r))
        pm, tl = failure_inputs(logits.detach(), targets, amask)
        if getattr(args, "head_nominate", False) or decide:
            # position-anchored events: fresh anchors from the CURRENT head, acceptance judged
            # on the anchor's read-horizon window (an example-mean would reject every real
            # needle fix on LM text), candidate plans relative to the anchor.
            z = position_reps(rheads, store, h_r, mem, args.grad_checkpoint)
            zt = trigger_features(rheads, z, store, mem, model.cfg.window_chunks)
            tr_sc, anchors = nominate(rheads, zt, pm)
            rep = z[torch.arange(ids.size(0), device=z.device), anchors]
            rep_t = zt[torch.arange(ids.size(0), device=zt.device), anchors]
            amask = anchor_window(anchors, ids.size(1), args.accept_horizon or C) & amask
            kb = (anchors // C).clamp(max=mem.residents.size(1) - 1)
            res_at = mem.residents[torch.arange(ids.size(0), device=ids.device), kb]
            val_at = mem.valid[kb]
        else:
            rep = rheads.condition(store, mem.residents[:, -1], mem.valid[-1],
                                   rheads.rep(h_r, pm, tl))
            rep_t = rep
            res_at = mem.residents[:, -1]
            val_at = mem.valid[-1][None].expand(ids.size(0), -1)
        ev = {}
        if decide:                                            # per-row regime: sweep = explore rows
            g = torch.Generator().manual_seed(rstate["fl"] if rstate else 0)   # + (1-trust) coin
            trust = rstate["trust"] if rstate else 0.0
            sweep = explore | (torch.rand(ids.size(0), generator=g) < (1.0 - trust))
        if args.retrieve_propose:
            def pf(fp):
                top = dict(propose_plan(rheads, store, rep, fp, C, args.retrieve_propose))
                if sweep is None:
                    return [(b, top[b]) for b, _ in fp]
                return [(b, s if sweep[b] else top[b]) for b, s in fp]   # sweep rows keep the full plan
    else:
        qgrabs = qhooks = None
        if quest_acc is not None:
            from experiments.quest_shadow import install_qkv_hooks
            qgrabs, qhooks = install_qkv_hooks(model)
        logits, mem, sel_d, sel_ids, sel_scores, sel_d_beh = token_step(
            model, scorer, ids, args.grad_checkpoint, sample_temp=sample_temp,
            return_scores=True, backbone_grad=False, detach_scorer_emb=det_emb,
            scorer_target=scorer_target, return_behavior=True)
        if qhooks is not None:
            for h in qhooks:
                h.remove()
        ev = {}                                               # the search fills plan/searched/accepted.
        # Unconditional since 2026-08-23: this used to live under the quest-shadow guard, so a
        # headless run WITHOUT --quest-shadow passed events=None and silently lost every search
        # diagnostic (candidate_diag, cstar_precision) AND the ranking credit's field.
        # Label-driven anchoring (2026-08-18 khopfix3 postmortem): the heads path always
        # WINDOWED acceptance around the nominated anchor ("an example-mean would reject every
        # real needle fix"); the headless path fell back to the full-answer mean, which dilutes
        # a verified single-chunk fix ~25x on khop-length answers — zero acceptances over 140
        # epochs at 91% single-chunk-fixable. The label replaces the head: anchor each row at
        # its WORST answer position (argmax per-position loss), then the same windowed
        # acceptance and anchored candidate plan the heads flow used.
        pm, tl = failure_inputs(logits.detach(), targets, amask)
        anchors = tl.masked_fill(~pm, float("-inf")).argmax(1)
        amask = anchor_window(anchors, ids.size(1), args.accept_horizon or C) & amask
    per_ex = per_example_answer_loss(logits, targets, amask)      # windowed when anchored
    alive = ids.size(0) if anchors is not None else int((per_ex.detach() > args.recovery_trigger).sum())
    use_filter = bool(args.search_topk or args.search_first or args.search_spread)
    ff = candidate_features(model, ids, logits, amask, target_ids=label_ids) if use_filter and pf is None else None
    sargs = argparse.Namespace(**{**vars(args), "recovery_max": ids.size(0),
                                  **({"recovery_trigger": -1e30} if anchors is not None else {}),
                                  **({"search_fallback": 0} if decide else {}),   # v3: no escalation —
                                  **({"search_fallback": 1}
                                     if getattr(args, "quest_topk", 0) and not decide else {})})
    qs = None
    if quest_acc is not None and rheads is None and alive:
        from experiments.quest_shadow import flush_scores
        qs = flush_scores(model, ids, amask, mem, qgrabs)
        qgrabs = None
    if getattr(args, "quest_topk", 0) and qs is not None and pf is None:
        # Quest as the search proposer (2026-08-24): the flush already computed
        # the per-chunk Quest bound for every row — the SAME ranking the deployment self-heal
        # uses. Search only each row's top-K candidates by that bound; the forced
        # --search-fallback pass re-searches the complement for any row the filtered pass
        # fails, so what changes is the search COST, never its acceptance semantics.
        qb = qs["bound"]

        def pf(fp):
            return [(b, starts[qb[b, (starts // C).long()].argsort(descending=True)
                               [:args.quest_topk]]) for b, starts in fp]
    # token_step(backbone_grad=False) already measured this baseline with dropout off.
    # Keep the same evaluation reader for acceptance; corrected-reader training below stays on.
    with reader_eval(model):
        L, _, nr, red, ntrue = recovery_credit(model, ids, amask, per_ex.detach(),    # rejected top-1 stays
                                               sel_d, sel_ids, C, sargs, device, mem,  # rejected; sweeps come
                                               needle_starts=oracle_keep_from_spans(spans, C, device),  # from
                                               filter_feats=ff, rescore=rescore, norm_n=norm_n,  # trust coins
                                               events=ev, propose_fn=pf, anchors=anchors,
                                               placebo_n=getattr(args, "placebo_rows", 0),
                                               sel_scores=sel_scores, sel_d_beh=sel_d_beh, target_ids=label_ids)
    if qs is not None:
        from experiments.quest_shadow import join_outcomes
        join_outcomes(qs, ev, quest_acc)
    if decide and rstate is not None and sweep is not None:
        # trust + tau learn ONLY from sweep rows: their verdicts are head-independent, so the
        # heads never grade their own homework. tau pairs (trigger logit, accepted?) feed the
        # precision calibration; trust EMA tracks whether the query head's top-1 matches the
        # sweep's accepted C*.
        acc_by = {}
        for b, cs, _ in ev.get("accepted", []):
            acc_by.setdefault(b, set()).add(cs)
        plan_by = dict(ev.get("plan", []))
        with torch.no_grad():
            sc_all = rheads.scores(store, rep)
        ts = tr_sc.detach()
        rule = getattr(args, "trigger_rule", "ucb")
        props = None
        if rule == "ucb" and rstate.get("fit") is not None:
            # propensity recorded at the FLUSH-time rate: selection happened at the stash-time
            # rate <= 8 optimizer steps earlier — a documented approximation, bounded by the
            # IPW clip. Cold start (no fit): uniform inclusion, weight constant -> prop 1.
            props = ucb_fire_rate(rstate["fit"], ts.cpu(), getattr(args, "ucb_beta", 1.0))
        for b in sweep.nonzero().flatten().tolist():
            prop = float(props[b].clamp(min=1e-6)) if props is not None else 1.0
            rstate["pairs"].append((float(ts[b]), 1.0 if b in acc_by else 0.0, prop))
            if b in acc_by and b in plan_by and len(plan_by[b]):
                s = torch.as_tensor(plan_by[b])
                top = int(s[sc_all[b, (s // C).to(sc_all.device)].argmax()])
                rstate["trust"] = args.trust_ema * rstate["trust"] \
                    + (1 - args.trust_ema) * (1.0 if top in acc_by[b] else 0.0)
        if rule == "ucb":
            rstate["fit"] = fit_platt(list(rstate["pairs"]), clip=getattr(args, "ipw_clip", 20.0))
            rstate["tau"] = rstate["fit"]["tau"] if rstate["fit"] is not None else float("inf")
        elif rule == "prob":
            rstate["tau"] = calibrate_platt(list(rstate["pairs"]))
        else:
            rstate["tau"] = calibrate_tau(list(rstate["pairs"]), args.trigger_precision)
    L_conf, n_conf = per_ex.new_zeros(()), 0
    if decide and getattr(args, "confirm_weight", 0.0) and ev is not None and sweep is not None:
        # Verified-rejection credit (2026-07-19): a sweep that accepted NOTHING
        # tried every candidate individually and none helped at this anchor — each searched
        # eviction is verified harmless, so push the scorer's confidence UP on exactly those
        # realized drops. The bandit's missing negative reward: the counterweight to junk
        # accepts pushing irrelevant chunks up at convergence. Sweep rows only (verdicts are
        # head-independent); accepted rows are excluded (their rejects are contaminated by
        # "C* was the fix"). Note the multiplicity: ~one confirm per searched candidate vs
        # one credit per accepted event — hence the much smaller default weight.
        acc_rows = {b for b, _, _ in ev.get("accepted", [])}
        diffuse_rows = ev.get("diffuse_rows", set())          # A-guard rows are NOT verified
        ids_c = sel_ids.cpu()                                 # rejections — the guard fired
        dec_c = mem.decisions.cpu()                           # BECAUSE many candidates helped
        for b, starts in ev.get("searched", ev.get("plan", [])):   # only the candidates the
            # search actually ran are verified (a truncated plan is not a verified rejection)
            if b in acc_rows or b in diffuse_rows or not bool(sweep[b]):
                continue
            for cs in starts.tolist():
                hit = ids_c[:, b, :] == cs
                for t in hit.any(1).nonzero().flatten().tolist():
                    idx = int(hit[t].nonzero()[0, 0])
                    if int(dec_c[b, t]) == cs // C:           # confirm only the REALIZED drop —
                        # mem.decisions records what the (possibly sampled) sweep actually did;
                        # the drop-softmax argmax is the greedy victim, wrong under
                        # --evict-sample-temp (2026-08-03 audit)
                        L_conf = L_conf - torch.log(sel_d[t, b, idx].clamp(min=1e-6))
                        n_conf += 1
        L_conf = L_conf / (norm_n or ids.size(0))
    L_corr = per_ex.new_zeros(())
    if decide and getattr(args, "corrected_weight", 0.0) and ev.get("accepted"):
        # close the loop on the reader: one with-grad pass on each accepted event's corrected
        # membership (backbone-only — no ste weights; the scorer's signal is the credit).
        # The edit ranking is the BEHAVIOR policy's under EMA (counterfactual trajectories
        # belong to the policy that acted).
        ef = mask_edit_fn(model, mem, sel_d if sel_d_beh is None else sel_d_beh, sel_ids)
        best = {}                                             # one corrected pass per ROW (argmin
        for b_, cs_, ls_ in ev["accepted"]:                   # loss): the multi-positive set is a
            if b_ not in best or ls_ < best[b_][2]:           # HEADS label; L_corr is a backbone
                best[b_] = (b_, cs_, ls_)                     # term and must not scale with the
        acc = list(best.values())                             # set size (2026-08-03 audit)
        mems = cat_memberships([ef(b, torch.tensor([cs // C])) for b, cs, _ in acc]).to(ids.device)
        rows = torch.tensor([b for b, _, _ in acc], device=ids.device)
        lg = forward_parallel(model, ids[rows], mems, grad_checkpoint=args.grad_checkpoint)
        corr = per_example_answer_loss(lg, targets[rows], amask[rows])
        if len({b for b, _, _ in acc}) < len(acc):
            corr = corr * _accepted_row_weights(acc, device)
        L_corr = corr.sum() / (norm_n or ids.size(0))
    L_hd, hm = per_ex.new_zeros(()), None
    if rheads is None:
        # Headless diagnostics (2026-08-23): the search/credit telemetry used to ride the heads'
        # hm and was silently DROPPED after the heads deletion — credit_occurrences, the
        # candidate diag, and the new rank_* keys all read 0 upstream while the terms trained.
        # Zeroed head keys keep the consumer's contract; tensors stay empty.
        hm = {"head_top1": 0, "head_top4": 0, "head_rank_auc": 0, "head_chance": 0,
              "head_skill_events": 0, "head_auc_events": 0, "head_events": 0,
              "head_positive_candidates": 0, "trigger_scores": torch.empty(0),
              "trigger_labels": torch.empty(0), "margin_scores": torch.empty(0),
              "flush_rows": ids.size(0), "sweep_rows": ids.size(0),
              "accepted_sweep": len({b for b, _, _ in ev.get("accepted", [])}),
              "accepted_proposal": 0,
              "plan_candidates": sum(len(s) for _, s in ev.get("plan", [])),
              **ev.get("candidate_diag", {}), **ev.get("credit_diag", {})}
    if rheads is not None:
        L_nce, L_trig, hm = retrieval_losses(rheads, store, rep, ev, C, ids.size(0), device,
                                             residents=res_at, rep_trigger=rep_t, valid=val_at,
                                             sweep_rows=(set(sweep.nonzero().flatten().tolist())
                                                         if sweep is not None else None))
        L_hd = L_nce + L_trig
        accepted_rows = {b for b, _, _ in ev.get("accepted", [])}
        nsweep = int(sweep.sum()) if sweep is not None else ids.size(0)
        hm.update({"flush_rows": ids.size(0), "sweep_rows": nsweep,
                   "plan_candidates": sum(len(s) for _, s in ev.get("plan", [])),
                   "accepted_sweep": sum(sweep[b].item() for b in accepted_rows) if sweep is not None else len(accepted_rows),
                   "accepted_proposal": sum(not sweep[b].item() for b in accepted_rows) if sweep is not None else 0,
                   **ev.get("candidate_diag", {}),
                   **ev.get("credit_diag", {})})
    if diagnostic_tasks is not None:
        hm['task_counts'] = flush_counts(diagnostic_tasks, ev)
    return L, L_corr, L_conf, n_conf, nr, red, ntrue, ids.size(0), alive, L_hd, hm


def local_step(model, scorer, ids, grad_checkpoint=False):
    """Parallel-token-only: memory-independent scores -> closed-form membership (CPU replay of
    prefix-top-M) -> one bar-STE-weighted forward. Returns (logits, mem, scores)."""
    feats = frozen_features(model, ids, "tokens")
    if grad_checkpoint:            # the scorer runs B*T instances; recompute its activations in backward
        scores = torch.utils.checkpoint.checkpoint(scorer, feats, use_reentrant=False)
    else:
        scores = scorer(feats)                                          # [B, T]
    mem = replay(ids.size(0), scores.size(1), model.cfg, torch.device("cpu"),
                 decide_frozen(scores.detach().cpu())).to(ids.device)
    logits = forward_parallel(model, ids, mem, ste_w=frozen_ste_w(scores, mem, model.cfg),
                              grad_checkpoint=grad_checkpoint, embeddings=feats.flatten(1, 2))
    return logits, mem, scores


def local_mask_fn(model, scorer, ids):
    with torch.no_grad():
        return local_step(model, scorer, ids)[1]


def frozen_edit_fn(scores, cfg):
    """Parallel mode's 'live policy except keep c' is exact and closed-form: the policy IS the
    scores, so protecting c = setting s(c) = +inf and replaying."""
    s = scores.detach().cpu()

    def edit_fn(b, cand_chunks):
        K = len(cand_chunks)
        s_edit = s[b].repeat(K, 1)
        s_edit[torch.arange(K), cand_chunks.cpu()] = float("inf")
        return replay(K, s.size(1), cfg, torch.device("cpu"), decide_frozen(s_edit))
    return edit_fn


def margin_credit(scores, mem, accepted, cfg):
    """Parallel mode's recovery credit: push each accepted C* above the bar that evicted it,
    softplus((bar_at_drop - s_C*)/tau). A C* with no drop event gets no credit."""
    L = scores.new_zeros(())
    if mem.E == 0 or not accepted:
        return L
    bar = scores.gather(1, mem.decisions).cummax(1).values.detach()
    average = len({b for b, _, _ in accepted}) < len(accepted)
    weights = _accepted_row_weights(accepted, scores.device) if average else [1.0] * len(accepted)
    for weight, (b, cstar, _) in zip(weights, accepted):
        c = cstar // cfg.chunk_size
        drops = (mem.decisions[b] == c).nonzero()
        if drops.numel():
            L = L + weight * F.softplus((bar[b, int(drops[0, 0])] - scores[b, c]) / cfg.ste_temp)
    return L / scores.size(0)                                 # per-batch mean, matching recovery_credit


def explore_measure(sel_scores, T: float, norm: bool = False) -> torch.Tensor:
    """Expected NON-GREEDY eviction decisions per sequence under Boltzmann sampling at
    temperature T: sum over decisions of (1 - mass on the greedy argmin). Computed post-hoc
    from the online scores (standardized first under --score-norm, matching the sampled
    policy), so the sweep and its CUDA graph stay untouched. [E, B, S] -> scalar batch mean."""
    s = standardize_scores(sel_scores.detach()) if norm else sel_scores.detach()
    q = torch.softmax(-s / max(T, 1e-8), -1).amax(-1)          # [E, B]: greedy-action mass
    return (1 - q).sum(0).mean()


def explore_temp(T_prev, measured, target: float, T0: float, eta: float):
    """One epoch of the exploration-budget controller (--evict-explore-budget): multiplicative
    feedback toward the scheduled trajectory-level budget, clamped to 2x per epoch — the
    supervised twin of soft-actor-critic's automatic temperature tuning. A fixed temperature
    spends per-DECISION entropy, so train/eval trajectory agreement decays as q^E; the budget
    is per-SEQUENCE, so exploration no longer scales with the eviction count. target <= 0.05
    pins the endpoint: the remaining hard epochs train GREEDY, killing the train/eval policy
    mismatch. A zeroed temperature never resurrects (the target schedule is monotone)."""
    if target <= 0.05:
        return 0.0
    if T_prev is None:
        return T0
    if T_prev <= 0 or measured is None or measured <= 0:
        return T_prev
    return T_prev * min(2.0, max(0.5, (target / measured) ** eta))


def build_optimizers(args, model, scorer, rheads, noscorer):
    """The joint AdamW, or --split-opt's two: [reader] | [scorer + retrieval heads]. Same parameter
    set, same lr/betas/wd, and both stepped on the same schedule either way — the split exists ONLY
    so the two sides stop sharing one clip budget (a weight-64 recovery flush spike otherwise
    consumes the norm and scales the backbone gradient down in the same step). No timescale
    separation: the EMA-style slow scorer was evaluated and rejected. Parameters are neither
    recreated nor re-wrapped, so AdamW's in-place updates stay visible to the captured CUDA-graph
    sweep, which reads scorer weights by pointer."""
    aux = [] if noscorer else itertools.chain(scorer.parameters(),   # recency: backbone only, scorer inert
                                            *([rheads.parameters()] if rheads else []))
    mk = lambda ps: torch.optim.AdamW(ps, lr=args.lr, weight_decay=args.weight_decay)
    if args.split_opt:
        return [mk(model.parameters()), mk(aux)]
    return [mk(itertools.chain(model.parameters(), aux))]


def clip_gradients(model, scorer, split, clip, scorer_clip):
    """Clip in place; return the PRE-clip norms (joint-or-reader, scorer-side or None). The clipped
    SETS are exactly the joint path's in both modes — model + scorer, retrieval heads unclipped —
    so --split-opt isolates the two budgets without changing which tensors are clipped. A bound
    <= 0 disables that side (returns None for it)."""
    reader = model.parameters() if split else itertools.chain(model.parameters(), scorer.parameters())
    return (torch.nn.utils.clip_grad_norm_(reader, clip) if clip > 0 else None,
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), scorer_clip)
            if split and scorer_clip > 0 else None)


def validate_args(args):
    """Every guard that depends ONLY on the argument namespace, extracted so a suite generator
    can run the same checks its runs will face (2026-08-04: all six headsoff heads_off rows died
    here on a ValueError before wandb.init — the arm stripped --head-decide but kept
    --head-arch v31, and the generator's parse_args round-trip could not see a guard that lived
    inside main()). Guards needing the built model or cfg stay in main(); this covers the class
    that a manifest can get wrong."""
    if args.anneal_restarts and not int(round(args.anneal_frac * args.epochs)):
        raise ValueError("--anneal-restarts needs --anneal-frac > 0 (there is no ramp to restart)")
    validate_vt_answer_weight(args)
    if args.vt_answer_weight != 1 and (args.distill_frac or args.oracle_warmup):
        raise ValueError("--vt-answer-weight is not supported with twin distillation or oracle warmup")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    if args.dropout and args.scorer_mode != "semi":
        raise ValueError("reader dropout is supported by the default --scorer-mode semi")
    if not 0.0 <= args.lr_min_frac <= 1.0:
        raise ValueError("--lr-min-frac is a fraction of --lr; it must be in [0, 1]")
    if args.chain_curriculum and args.task != "alias_chain":
        raise ValueError("--chain-curriculum is the alias two-phase ladder; other tasks keep "
                         "their own curricula")
    if args.quest_shadow and (args.retrieve or args.head_decide):
        raise ValueError("--quest-shadow is the heads-deleted regime's logger; it does not "
                         "instrument the head-decide flush branch (strip the head flags)")
    if args.recovery_language and args.task not in ("lm_vt", "ruler_vt"):
        raise ValueError("--recovery-language is only meaningful for the two-phase lm_vt / ruler_vt "
                         "curricula's preceding lm_text stages")
    if args.lm_samples and args.task not in ("lm_text", "lm_vt", "ruler_vt"):
        raise ValueError("--lm-samples needs an lm-family task (lm_text / lm_vt / ruler_vt)")
    if args.vt_lm_loss and args.task not in ("lm_vt", "ruler_vt"):
        raise ValueError("--vt-lm-loss adds text LM loss to the spliced-text tasks (lm_vt / "
                         "ruler_vt) only; lm_text already trains on every position")
    if args.train_retention_gate and not args.curriculum:
        raise ValueError("--train-retention-gate needs --curriculum")
    if args.scorer_grad_clip is not None and not args.split_opt:
        raise ValueError("--scorer-grad-clip is the scorer-side budget of --split-opt; without the "
                         "split there is one joint clip and the flag would silently do nothing")
    if args.curriculum_evict and args.train_retention_gate:
        raise ValueError("--curriculum-evict gates stages on val/exact; incompatible with --train-retention-gate")
    if not 0.0 <= args.scorer_ema_decay < 1.0:
        raise ValueError("--scorer-ema-decay must be in [0, 1)")
    if args.stage_gate_patience < 1 or args.stage_probe_examples < 1 or args.stage_max_epochs < 1:
        raise ValueError("curriculum patience, probe examples, and stage max must be positive")
    if args.language_stage_epochs < 0 or (args.language_stage_epochs
                                          and args.task not in ("lm_vt", "ruler_vt")):
        raise ValueError("--language-stage-epochs must be nonnegative and is only meaningful for the "
                         "two-phase lm_vt / ruler_vt curricula")
    if args.recovery_defer and args.scorer_mode != "semi":
        raise ValueError("--recovery-defer is implemented for the semi arm (token_step flush)")
    if args.head_nominate and not (args.retrieve and args.recovery_defer):
        raise ValueError("--head-nominate needs --retrieve (the trigger head) and --recovery-defer (the flush)")
    if args.head_decide and not (args.retrieve and args.recovery_defer):
        raise ValueError("--head-decide needs --retrieve (the heads) and --recovery-defer (the flush)")
    if args.head_decide and args.head_nominate:
        raise ValueError("--head-decide (v3) replaces --head-nominate (v2n); pick one")
    if args.head_arch in SET_ARCHES and not args.head_decide:
        raise ValueError(f"--head-arch {args.head_arch} is a recovery-v3.1+ heads revision; "
                         "it needs --head-decide")
    if min(args.locality_examples, args.generation_examples) < 1:
        raise ValueError("retention and generation metrics require at least one validation example")
    if args.evict_mode in ("recency", "recency_keep0", "random"):
        if (args.retrieve or args.head_decide or args.head_nominate or args.recovery_defer
                or args.distill_frac > 0):
            raise ValueError(f"--evict-mode {args.evict_mode} is a no-scorer baseline: incompatible with "
                             "--retrieve / --head-decide / --recovery-defer / --distill-frac (all need a scorer)")
        if args.split_opt:
            raise ValueError("--split-opt separates the reader's and scorer's clip budgets; a no-scorer "
                             "baseline has no scorer parameters to split off")
        if args.anneal_frac > 0:
            raise ValueError("annealed warmup trains the scorer; meaningless without one")
    if args.scorer_ema_decay and (args.scorer_mode != "semi" or args.evict_mode != "learned"):
        raise ValueError("--scorer-ema-decay is the semi TokenScorer's EMA target; incompatible with "
                         "--scorer-mode parallel and --evict-mode recency")
    if args.evict_explore_budget:
        if args.evict_explore_budget < 0 or args.evict_explore_eta <= 0:
            raise ValueError("--evict-explore-budget needs a non-negative budget and a positive eta")
        if args.evict_mode != "learned":
            raise ValueError("--evict-explore-budget controls the SAMPLED scorer policy; meaningless "
                             "without a learned scorer")
        if args.evict_sample_temp <= 0:
            raise ValueError("--evict-explore-budget needs --evict-sample-temp > 0 as the controller's "
                             "starting temperature")
        if args.score_ema:
            raise ValueError("--evict-explore-budget measures the sampled policy from the online scores; "
                             "--score-ema samples on smoothed scores the measurement cannot see")
    if args.quest_topk:
        if args.quest_topk < 0:
            raise ValueError("--quest-topk must be non-negative")
        if not args.quest_shadow:
            raise ValueError("--quest-topk ranks search candidates by the Quest bound; it needs "
                             "--quest-shadow's qkv hooks")
    if args.curriculum_mem_chunks is not None:
        if args.curriculum_mem_chunks < 1:
            raise ValueError("--curriculum-mem-chunks must be positive")
        if not args.curriculum:
            raise ValueError("--curriculum-mem-chunks sets the NOMINAL memory for the curriculum "
                             "ladder; it needs --curriculum")
    if args.evict_delay:
        if not 0 < args.evict_delay <= args.mem_chunks - 2:
            raise ValueError("--evict-delay must be positive and leave at least 2 live memory slots")
        if args.anneal_frac > 0:
            raise ValueError("--evict-delay with --anneal-frac is untested: the annealed-warmup "
                             "step mapping (w + M + e) assumes zero delay")
        if args.oracle_membership or args.oracle_warmup:
            raise ValueError("--evict-delay with oracle membership is untested: the force-keep "
                             "capacity is the live slate (M-K), not M")
        if args.position_mode != "original":
            raise ValueError("--evict-delay is implemented for original positions only")
    if args.lr_hold_epochs < 0 or args.lr_hold_epochs >= args.epochs:
        raise ValueError("--lr-hold-epochs must be non-negative and smaller than --epochs")
    if args.anneal_task_soft_epochs < 0:
        raise ValueError("--anneal-task-soft-epochs must be non-negative")
    if args.anneal_task_soft_epochs:
        first_task_epoch = 3 * args.language_stage_epochs + 1
        if not args.mkvt_short_curriculum or args.anneal_frac <= 0:
            raise ValueError("--anneal-task-soft-epochs needs --mkvt-short-curriculum (three fixed language stages) "
                             "and --anneal-frac > 0 (the soft machinery)")
        if int(round(args.anneal_frac * args.epochs)) >= first_task_epoch:
            raise ValueError("--anneal-task-soft-epochs: the language soft window must end before the first retrieval epoch")
        if first_task_epoch + args.anneal_task_soft_epochs - 1 > args.epochs:
            raise ValueError("--anneal-task-soft-epochs: the task soft window must end within --epochs")
    if args.eval_language and (args.task != "lm_vt" or not args.curriculum):
        raise ValueError("--eval-language needs the lm_vt two-phase curriculum")
    if args.mkvt_short_curriculum and (not args.curriculum or args.stage_schedule != "gated" or args.stop_at_exact != 0
                                       or args.ladder_triggered or args.chain_curriculum or not 0 <= args.stage_gate <= 1
                                       or args.language_stage_epochs < 1 or args.distill_frac > 0):
        raise ValueError("--mkvt-short-curriculum needs --curriculum with gated pacing, a gate in [0, 1], positive "
                         "--language-stage-epochs, no early stop, and no other curriculum shape or twin distillation")
    return args


def main():
    args = validate_args(parse_args())
    install_stop_handlers()
    if args.no_flex:
        import needle_task.ssa_parallel as _sp
        _sp.FLEX_ENABLED = False
    cfg = DataConfig(task=args.task, haystack=args.haystack, train_examples=args.train_examples,
                     context_length=parse_range(args.context_length), num_needles=parse_range(args.num_needles),
                     needle_length=parse_range(args.needle_length), max_seq_len=args.max_seq_len,
                     payload_vocab_size=args.payload_vocab_size, seed=args.seed, **assoc_recall_kwargs(args))
    if max_example_len(cfg) > cfg.max_seq_len:
        raise ValueError(f"max example length {max_example_len(cfg)} exceeds max_seq_len {cfg.max_seq_len}")
    tok = CharTokenizer(cfg)
    if atomic_mqar(cfg) and args.vt_lm_loss:
        raise ValueError("Atomic MQAR supervises query answers only; --vt-lm-loss must be 0")
    datasets = {s: NeedleDataset(cfg, s, tok) for s in ("train", "val")}

    random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = choose_device(args.device)

    mk = model_config(args, tok.vocab_size)                    # arg-only guards ran in validate_args
    if args.scorer_mode == "semi":
        model, scorer = build_semi_model(
            pad_id=tok.pad_id, score_ema=args.score_ema, score_norm=args.score_norm,
            scorer_dim=args.scorer_dim, scorer_layers=args.scorer_layers,
            scorer_age_gain=args.scorer_age_gain, scorer_pos_feats=args.scorer_pos_feats,
            device=device, **mk)
    else:
        model = build_ssa_model(pad_id=tok.pad_id, score_ema=args.score_ema,
                                score_norm=args.score_norm, **mk).to(device)
        model.scorer = torch.nn.Identity()
        assert args.window_chunks >= 1, "parallel scorer's radius-1 lookahead needs window_chunks >= 1"
        scorer = LocalScorer(model.cfg, radius=1, dim=args.scorer_dim, layers=args.scorer_layers).to(device)
    recency = args.evict_mode in ("recency", "recency_keep0")  # arg-only guards moved to validate_args
    keep0 = args.evict_mode == "recency_keep0"
    noscorer = args.evict_mode != "learned"    # recency + random share the no-scorer routing
                                               # (2026-08-11: generators must see them pre-launch)
    if not 0.0 <= args.anneal_frac < 1.0:
        raise ValueError("--anneal-frac is the SOFT fraction of --epochs; it must be in [0, 1) "
                         "(the recipe mandates a hard phase of at least half of training)")
    if not 0.0 <= args.anneal_ghost_decay < 1.0:
        raise ValueError("--anneal-ghost-decay is a per-round hazard; it must be in [0, 1)")
    soft_epochs = int(round(args.anneal_frac * args.epochs))
    if args.anneal_restarts:
        if not soft_epochs:
            raise ValueError("--anneal-restarts needs --anneal-frac > 0 (there is no ramp to restart)")
        if not args.anneal_soft_eval:
            raise ValueError("--anneal-restarts gates on val/soft_exact: --anneal-soft-eval required")
        if not 0.0 < args.anneal_soft_cap <= 0.9:
            raise ValueError("--anneal-soft-cap must be in (0, 0.9]")
    explore_T = expl_tgt = expl_last = ep_expl = None          # --evict-explore-budget state
    ep_expl_n = 0
    if args.anneal_frac > 0:
        if soft_epochs < 1:
            raise ValueError(f"--anneal-frac {args.anneal_frac} rounds to 0 of {args.epochs} epochs: "
                             "the soft phase would silently not exist")
        if args.scorer_mode != "semi" or noscorer or args.oracle_warmup or args.oracle_membership:
            raise ValueError("--anneal-frac is the semi arm's learned-eviction warmup: incompatible "
                             "with --scorer-mode parallel / --evict-mode recency / --oracle-warmup / "
                             "--oracle-membership (each of those owns the same opening epochs)")
        if args.init_ckpt:
            raise ValueError("--anneal-frac needs model.seg at its zero init: the annealed read has no "
                             "slot bias and so never trains seg, and a warm-started nonzero seg would "
                             "make the hard switch discontinuous")
        if not 0.0 < args.anneal_tau_min <= args.ste_temp:
            raise ValueError("--anneal-tau-min must lie in (0, --ste-temp]: tau anneals DOWNWARD")
        if args.anneal_distill_temp <= 0:
            raise ValueError("--anneal-distill-temp is a softmax temperature; it must be > 0")
    if (args.anneal_distill_weight or args.anneal_support) and not args.anneal_frac:
        raise ValueError("--anneal-distill-weight / --anneal-support act only on the SOFT read: "
                         "they need --anneal-frac > 0 (without it they are silent no-ops)")
    if args.anneal_support_mode != "cumulative" and not args.anneal_support:
        raise ValueError("--anneal-support-mode selects HOW --anneal-support masks: without "
                         "--anneal-support it is a silent no-op, which an arm name must not be")
    if args.anneal_head_weight and not (args.anneal_frac and args.retrieve):
        raise ValueError("--anneal-head-weight is the dense soft-phase head teacher: it needs "
                         "--anneal-frac > 0 and --retrieve (the heads it trains)")
    if args.anneal_head_weight and getattr(args, "head_nominate", False):
        raise ValueError("--anneal-head-weight conditions on the pooled answer-row rep, which "
                         "--head-nominate replaces with anchor nomination; run one or the other")
    if args.scorer_mode == "parallel" and args.ste_centered:
        raise ValueError("--scorer-mode parallel (deprecated) implements only the two-call STE: "
                         "pass --no-ste-centered explicitly (2026-08-03: centered became the "
                         "default and this arm silently kept the legacy form)")
    C = model.cfg.chunk_size
    backbone_params = num_parameters(model) - model.seg.numel()
    head_params = num_parameters(scorer) + model.seg.numel()
    if args.max_head_frac and head_params > args.max_head_frac * backbone_params:
        raise ValueError(f"selection head is {head_params / backbone_params:.1%} of backbone, above "
                         f"--max-head-frac {args.max_head_frac:.1%}")
    rheads = None
    if args.retrieve:
        if args.scorer_mode != "semi":
            raise ValueError("--retrieve is implemented for the semi arm")
        d_sum = args.scorer_dim if args.summary_source == "cls" else mk["d_model"]
        rheads = RetrievalHeads(mk["d_model"], d_sum, args.retrieve_dim, arch=args.head_arch).to(device)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        if "scorer_state_dict" in ck:
            scorer.load_state_dict(ck["scorer_state_dict"])
        if rheads is not None and "retrieval_state_dict" in ck:
            rheads.load_state_dict(ck["retrieval_state_dict"])
        print(f"warm start: loaded {sorted(k for k in ck if k.endswith('state_dict'))} from {args.init_ckpt}")
    scorer_ema = None
    if args.scorer_ema_decay > 0:                              # EMA TARGET phi-bar (after any warm start):
        scorer_ema = copy.deepcopy(scorer)                     # the BEHAVIOR policy; never optimized, never
        scorer_ema.requires_grad_(False)                       # in the graph — updated only by lerp_ below
    opts = build_optimizers(args, model, scorer, rheads, noscorer)
    opt = opts[0]                                              # the reader's (lr logging / bookkeeping)
    scorer_clip = args.grad_clip if args.scorer_grad_clip is None else args.scorer_grad_clip
    graphs = {} if args.cuda_graphs and device.type == "cuda" else None
    train_loader = make_loader(datasets["train"], tok.pad_id, args.batch_size, True, args.seed)
    val_loader = make_loader(datasets["val"], tok.pad_id, args.batch_size, False, args.seed + 1)
    retrieve_params = num_parameters(rheads) if rheads is not None else 0
    print(f"[token-level:{args.scorer_mode}] device={device} "
          f"backbone={backbone_params:,} head={head_params:,} head/backbone={head_params / backbone_params:.1%} "
          f"retrieval_heads={retrieve_params:,} (recorded separately; excluded from --max-head-frac by design) "
          f"C={C} M={model.cfg.mem_chunks} w={model.cfg.window_chunks} "
          f"head={args.scorer_layers}x{args.scorer_dim} oracle_warmup={args.oracle_warmup} "
          f"cuda_graphs={'on' if graphs is not None else 'off'}")
    task_soft = ((3 * args.language_stage_epochs + 1, 3 * args.language_stage_epochs + args.anneal_task_soft_epochs)
                 if args.anneal_task_soft_epochs else None)
    saw = SawtoothAnneal(soft_epochs, args.epochs, args.anneal_restarts,
                         args.anneal_restart_epochs, args.anneal_gate_ratio,
                         args.anneal_gate_floor, args.anneal_gate_patience,
                         args.anneal_soft_cap, task_soft=task_soft)
    if args.anneal_restarts:
        print(f"sawtooth anneal: up to {args.anneal_restarts} restarts of {saw.R} epochs from the "
              f"ramp midpoint; gate = soft_exact floor {args.anneal_gate_floor:g} / hard>= "
              f"{args.anneal_gate_ratio:g}x soft after {args.anneal_gate_patience} epochs; "
              f"soft cap {saw.soft_budget} of {args.epochs} epochs")
    if task_soft is not None:
        print(f"task-stage soft window: epochs {task_soft[0]}..{task_soft[1]} read the SOFT model again with a fresh "
              f"ramp (recovery pauses there and resumes at the handover)")
    if soft_epochs:
        print(f"annealed warmup: epochs 1..{soft_epochs} of {args.epochs} read the SOFT model "
              f"(lambda {1 / soft_epochs:.3g}..1 linear, tau {args.ste_temp:g}->{args.anneal_tau_min:g} "
              f"geometric, ghost_decay {args.anneal_ghost_decay:g}"
              + ((f", support[step] worst slate factor < log(prog/2), decisive means p>1/2 at switch"
                  if args.anneal_support_mode == "step" else
                  f", support -100->{math.log(0.5):.3g}") if args.anneal_support else "")
              + (f", mass distill w={args.anneal_distill_weight:g} temp={args.anneal_distill_temp:g}"
                 if args.anneal_distill_weight else "")
              + (f", dense head teacher w={args.anneal_head_weight:g} (mass primary, A_c logged)"
                 if args.anneal_head_weight else "")
              + f"); the hard code path resumes at epoch {soft_epochs + 1}, and every hard-phase "
                f"schedule counts epochs from there")

    rpath = resume_path(args.save_dir, args.wandb_name)
    resume_ck = load_resume(rpath, args.resume)
    validate_vt_answer_weight(args, resume_ck)
    validate_lr_schedule(args, resume_ck)
    validate_mkvt_curriculum_resume(args, resume_ck)
    if resume_ck is not None:                                  # module state now; loop state below
        model.load_state_dict(resume_ck["model_state_dict"])
        scorer.load_state_dict(resume_ck["scorer_state_dict"])
        if scorer_ema is not None:
            scorer_ema.load_state_dict(resume_ck["scorer_ema_state_dict"])
        if rheads is not None:
            rheads.load_state_dict(resume_ck["retrieval_state_dict"])
        for o, sd in zip(opts, resume_ck["opt_state_dicts"]):
            o.load_state_dict(sd)
        saw.__dict__.update(resume_ck["saw"])
    with wandb_context(args, cfg, mk, num_parameters(model) + num_parameters(scorer),
                       resume_id=resume_ck.get("wandb_id") if resume_ck else None,
                       checkpoint_path=rpath, resume_ck=resume_ck) as run:
        if resume_ck and resume_ck.get("wandb_history", {}).get("finished"):
            return  # Final model and metrics are durable; the context only finishes their upload.
        if run is not None:
            run.define_metric("global_step"); run.define_metric("*", step_metric="global_step")
            run.config.update({f"train_{k}": v for k, v in vars(args).items()
                               if v is None or isinstance(v, (bool, int, float, str))}, allow_val_change=True)
            if args.scorer_mode == "semi":
                run.config.update({"scorer_dropout": 0.0, "recovery_reader_dropout": 0.0,
                                   "hard_train_attention": "gather" if args.dropout else "auto"})
            run.summary.update({"params/backbone": backbone_params, "params/selection_head": head_params,
                                "params/retrieval_heads": retrieve_params})   # always recorded
        step = 0
        stop_hits = 0
        groups, gstate = noise_groups(model, extra_scorer=scorer), {}
        cur = None
        val_ds = datasets["val"]
        n_train = len(datasets["train"])
        use_filter = bool(args.search_topk or args.search_first or args.search_spread)
        rescore = None
        if args.recovery_rescore and args.scorer_mode == "semi":
            def rescore(ids_rows, mem_rows, protect):          # exact POLICY re-run: embeddings are mask-free;
                feats_r = frozen_features(model, ids_rows, "tokens")   # the policy is the EMA target when on
                return sweep_decisions(scorer_ema or scorer, feats_r, feats_r.size(1), model.cfg, protect=protect)
        if args.curriculum:
            make = (Curriculum.for_chain if args.chain_curriculum
                    else Curriculum.for_evictions if args.curriculum_evict
                    else partial(Curriculum.for_task, ladder_triggered=args.ladder_triggered))
            # --curriculum-mem-chunks: ladder at a NOMINAL memory size instead of the model's, so a
            # zero-eviction model (e.g. M=53 on alias3) trains on the byte-identical data schedule
            # its M=16 baseline and the transformer arms saw (the m53cur diagnosis, 2026-08-11:
            # aliasdiag's m53 ran FIXED-length because its own ladder degenerates at E == 0).
            cur = (Curriculum.for_mkvt_short(cfg, args.epochs, args.language_stage_epochs, args.stage_tail, args.stage_gate)
                   if args.mkvt_short_curriculum else
                   make(cfg, C, args.curriculum_mem_chunks or model.cfg.mem_chunks,
                        model.cfg.window_chunks, args.stage_gate, args.stage_max_epochs))
            train_loader, val_loader, val_ds = stage_loaders(cfg, cur.overrides, 0, tok, args.batch_size, args.seed)
            print(f"curriculum stages: {cur.summary}")
        # --eval-final-task: the unchanged final task (the base DataConfig's held-out split) every epoch.
        target_loader = (make_loader(datasets["val"], tok.pad_id, args.batch_size, False, args.seed + 1)
                         if args.eval_final_task else None)
        language_loader = language_eval_loader(cfg, cur if args.mkvt_short_curriculum else None, args, tok) if args.eval_language else None
        fixed_k = 0                                            # 0 = gated pacing, or nothing to pace
        if args.stage_schedule == "fixed":
            if cur is not None:
                fixed_k, plan = fixed_stage_plan(len(cur.stages), args.epochs, args.stage_tail)
                print(f"fixed stage schedule: K={fixed_k} epochs per non-final stage, plan={plan}")
            print("fixed stage schedule: --stop-at-exact ignored (arm parity needs the full epoch budget)")
        twin = twin_opt = None
        n_distill = 0
        if args.distill_frac > 0:
            assert args.curriculum, "--distill-frac warms up the first curriculum stages; needs --curriculum"
            from needle_task.model import build_model
            twin = build_model(pad_id=tok.pad_id, **mk).to(device)
            twin_opt = torch.optim.AdamW(twin.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            # lm_vt: the twin distills over the LANGUAGE phase (all lm_text stages) — that is
            # the "teach language first" warmup — then recovery takes over for the VT task.
            n_distill = (sum(1 for s in cur.stages if s.get("task") == "lm_text")
                         if args.task in ("lm_vt", "ruler_vt")
                         else math.ceil(args.distill_frac * len(cur.lens)))
            print(f"distill warmup: stages 0..{n_distill - 1} of {len(cur.lens)} (pure distillation, no search)")
        rstate = {"tau": float("inf"), "trust": 0.0, "pairs": deque(maxlen=512), "fit": None,
                  "fl": 0, "exp_acc": 0.0} if args.head_decide else None   # v3 state persists across epochs
        quest_acc = ({"top1": [], "auc": [], "exact_auc": [], "trig": []}
                     if args.quest_shadow else None)
        live_hard_epochs = live_searched = live_accepted = 0  # recovery-liveness guard state

        def build_mask_fn():                                   # eval/deployment membership = the policy
            if noscorer:                                       # the reader trained under
                return (lambda ids_: recency_mask_fn(model, ids_, keep0)) if recency else \
                       (lambda ids_: random_mask_fn(model, ids_))
            if args.scorer_mode == "semi":
                return lambda ids_: token_mask_fn(model, scorer_ema or scorer, ids_)
            return lambda ids_: local_mask_fn(model, scorer, ids_)
        mask_fn = None

        def checkpoint(epoch, **status):
            checkpoint_training(rpath, {
                "epoch": epoch, "wandb_id": run.id if run is not None else None, "args": vars(args),
                "model_state_dict": model.state_dict(), "scorer_state_dict": scorer.state_dict(),
                **({"scorer_ema_state_dict": scorer_ema.state_dict()} if scorer_ema is not None else {}),
                **({"retrieval_state_dict": rheads.state_dict()} if rheads is not None else {}),
                **({"twin_state_dict": twin.state_dict(), "twin_opt_state_dict": twin_opt.state_dict()}
                   if twin is not None else {}),
                "opt_state_dicts": [o.state_dict() for o in opts], "saw": dict(vars(saw)),
                "loop": {"step": step, "stop_hits": stop_hits, "gstate": gstate,
                         "cur": (cur.stage, cur.epochs_here, cur.gate_hits) if cur is not None else None,
                         "train_gen": loader_gen_state(train_loader),
                         "live": (live_hard_epochs, live_searched, live_accepted),
                         "explore": (explore_T, expl_tgt, expl_last,
                                     float(ep_expl) if ep_expl is not None else None, ep_expl_n),
                         "quest_acc": quest_acc, "rstate": rstate, "rng": rng_state()}}, run, **status)

        start_epoch = 1
        if resume_ck is not None:                              # loop-carried state (see needle_task.resume)
            lp = resume_ck["loop"]
            step, stop_hits = lp["step"], lp["stop_hits"]
            gstate.clear(); gstate.update(lp["gstate"])
            if cur is not None:
                cur.stage, cur.epochs_here, cur.gate_hits = lp["cur"]
                train_loader, val_loader, val_ds = stage_loaders(cfg, cur.overrides, cur.stage, tok,
                                                                 args.batch_size, args.seed)
            set_loader_gen_state(train_loader, lp["train_gen"])
            live_hard_epochs, live_searched, live_accepted = lp["live"]
            explore_T, expl_tgt, expl_last, ep_expl_v, ep_expl_n = lp["explore"]
            ep_expl = torch.tensor(ep_expl_v, device=device) if ep_expl_v is not None else None
            quest_acc, rstate = lp["quest_acc"], lp["rstate"]
            if twin is not None:
                twin.load_state_dict(resume_ck["twin_state_dict"]); twin_opt.load_state_dict(resume_ck["twin_opt_state_dict"])
            set_rng_state(lp["rng"])
            start_epoch = resume_ck["epoch"] + 1
            print(f"[resume] {args.wandb_name}: continuing at epoch {start_epoch}/{args.epochs} "
                  f"(step {step}, stage {cur.stage if cur is not None else '-'}, soft_seen {saw.soft_seen})", flush=True)
        epoch = start_epoch - 1
        training_complete = bool(resume_ck and resume_ck.get("wandb_history", {}).get("training_complete"))
        if isinstance(run, CheckpointedRun):
            checkpoint(epoch, training_complete=training_complete)  # Persist identity before epoch 1.
        for epoch in range(start_epoch, start_epoch if training_complete else args.epochs + 1):
            early_stop = False
            answer_weight = vt_answer_weight(args, train_loader.dataset.cfg.task)
            if args.fresh_data:
                train_loader.dataset.refresh(epoch)
            if args.lr_decay != "none" or args.lr_hold_epochs:
                cur_lr = args.lr * schedule_factor(args, epoch)
                for o in opts:
                    for g in o.param_groups:
                        g["lr"] = cur_lr
            saw_prog = saw.point(epoch)                       # sawtooth: initial ramp or a tooth
            soft_on = saw_prog is not None                    # the annealed dense read (--anneal-frac)
            anneal = None
            if soft_on:                                       # lambda linear to 1, tau geometric to the floor
                prog = saw_prog
                anneal = (prog,                                # tau exponent = prog (== epoch/S on
                          args.ste_temp * (args.anneal_tau_min  # the initial segment), so the FINAL
                                           / args.ste_temp) ** prog,                    # soft epoch reaches
                                                               # tau_min exactly ((epoch-1)/S never
                                                               # got there; 2026-08-03 audit)
                          args.anneal_ghost_decay,
                          1.0 + (args.anneal_gain_max - 1.0) * prog,
                          (math.log(prog / 2)                                    # step: worst factor
                           if args.anneal_support_mode == "step" else            # < log(prog/2), i.e.
                           SUPPORT_OPEN + prog * (math.log(0.5) - SUPPORT_OPEN))  # lam p > 1 - prog/2;
                          if args.anneal_support else None,                      # cumulative: masks
                          args.anneal_support_mode == "step")                    # nothing -> log 0.5
            # Every HARD-phase schedule counts epochs since the switch. The soft phase optimizes a
            # different forward, so it cannot serve as --recovery-warmup's reader warmup (the gate
            # exists so credit fires only once the reader can score the counterfactual it is
            # crediting), nor spend the eviction-sampler / exploration anneals the hard phase
            # budgets. soft_epochs == 0 makes hard_ep == epoch, i.e. bit-identical legacy arithmetic.
            # (Under --curriculum the warmup disjunct is moot anyway: every pilot arm is a curriculum
            # run, so recovery is live from the first hard epoch.)
            hard_ep = epoch - saw.soft_seen               # teeth pause the hard-phase clocks
            distill_on = twin is not None and cur.stage < n_distill and not soft_on
            rec_on = recovery_active(args, hard_ep, cur, distill_on, noscorer, soft=soft_on)
            if args.evict_explore_budget and not soft_on:
                # budget mode: last epoch's measurement feeds the controller; the target anneals
                # linearly to zero across the hard phase (see explore_temp for why per-sequence)
                expl_last = float(ep_expl / ep_expl_n) if ep_expl_n else None
                hard_total = max(args.epochs - soft_epochs - args.anneal_task_soft_epochs, 1)
                expl_tgt = args.evict_explore_budget * max(0.0, 1.0 - (hard_ep - 1) / max(hard_total - 1, 1))
                explore_T = explore_temp(explore_T, expl_last, expl_tgt,
                                         args.evict_sample_temp, args.evict_explore_eta)
                evict_T = explore_T
            else:
                evict_T = 0.0 if soft_on else args.evict_sample_temp * args.evict_sample_decay ** (hard_ep - 1)
            model.train(); scorer.train()
            ep_trig = ep_rec = ep_true = ep_conf = 0; ep_red = 0.0
            ep_sweep = ep_flush = ep_plan = ep_acc_sweep = ep_acc_prop = 0
            ep_credit_n = ep_credit_real = 0; ep_credit_p = ep_credit_rank = ep_credit_margin = 0.0
            ep_credit_pair = ep_credit_victim = ep_credit_adv = 0.0
            ep_cf = {k: 0.0 for k in ("rows", "searched", "passing", "secondary", "multi_rows", "diffuse_rows",
                                      "positive_rows", "truth_rows", "true_searchable", "true_passing",
                                      "best_true", "true_rel_sum", "true_rel_sq", "true_n",
                                      "false_rel_sum", "false_rel_sq", "false_n",
                                      "accepted_candidates", "accepted_rows",
                                      "rank_rows", "rank_cands", "rank_loss_sum")}
            ep_loss = torch.zeros((), device=device)    # GPU accumulators, ONE sync at epoch end
            ep_expl = torch.zeros((), device=device); ep_expl_n = 0   # exploration budget measurement
            ep_sel = torch.zeros(len(SCORER_TELEMETRY_KEYS), device=device); ep_slates = 0
            ep_om = torch.zeros(2, device=device); ep_om_n = 0     # mean resident / ghost omega
            ep_dkl = torch.zeros((), device=device); ep_dkl_n = 0  # mass -> scorer listwise KL
            ep_hkl = torch.zeros((), device=device); ep_hbce = torch.zeros((), device=device)
            ep_hd_n = 0                                            # mass -> HEAD dense teacher
            ep_ac_agree = ep_ac_corr = 0.0; ep_ac_n = ep_ac_corr_n = 0   # A_c-vs-mass ablation log
            tr_counts = torch.zeros(4, dtype=torch.long, device=device)   # answer tokens correct/total, exact, examples
            ep_terms = {k: [] for k in ("train/loss_base", "train/loss_recovery_weighted",
                                        "train/loss_retrieval_weighted", "train/loss_corrected_weighted",
                                        "train/loss_confirmation_weighted", "train/loss_total")}
            ep_diag = {}
            rbuf = []; rsteps = rwin = ep_buf = ep_alive = 0   # deferred recovery window + self-heal audit
            timers = {} if args.profile else None
            ep_h1 = ep_h4 = ep_auc = ep_chance = 0.0; ep_hev = ep_hpos = ep_hsk = ep_hauc = 0
            trig_s = []; trig_l = []; marg_s = []
            t0 = time.time(); ep_tokens = 0
            bar = tqdm(train_loader, desc=f"ep{epoch} {'soft' if soft_on else 'rec' if rec_on else 'warmup'}",
                       leave=False)
            for bi, batch in enumerate(bar):
                observe_preemption(run)
                last_batch = bi == len(train_loader) - 1
                ids = batch["input_ids"].to(device); amask = batch["answer_mask"].to(device)
                targets = answer_targets(batch, ids)
                label_ids = targets if "target_ids" in batch else None
                terms = {}; policy = None
                for o in opts: o.zero_grad(set_to_none=True)   # at step START: the flush
                                                              # split (below) backwards early
                grab = mass_a = ghost_a = None                # dense-head/A_c state, reset per batch
                diag_now = bool(args.diagnostic_every and (step + 1) % args.diagnostic_every == 0)
                ep_tokens += ids.numel()
                if args.noise_every and not distill_on and not noscorer and not soft_on \
                        and (step + 1) % args.noise_every == 0 and ids.size(0) >= 2:
                                                              # soft: the probe's half-batch loss is the
                                                              # HARD read, not the loss being optimized
                    def gn_half(s):                            # the arm's full training loss on one half of the batch
                        if not rec_on and args.oracle_warmup:
                            return warmup_loss(model, {"needle_spans": batch["needle_spans"][s]}, ids[s], amask[s], C,
                                               device, args.grad_checkpoint, target_ids=targets[s])[0]
                        if args.scorer_mode == "semi":
                            lg, m2, sd, si_, ss, *beh = token_step(
                                model, scorer, ids[s], args.grad_checkpoint, graphs, return_scores=True,
                                sample_temp=evict_T,           # the probe must measure the SAMPLED
                                read_ste=args.read_ste, ste_centered=args.ste_centered,   # membership
                                detach_scorer_emb=args.detach_scorer_emb, scorer_target=scorer_ema,   # training
                                return_behavior=scorer_ema is not None)   # optimizes (2026-08-03 audit)
                            pe = per_example_answer_loss(lg, targets[s], amask[s])
                            cred = recovery_credit(model, ids[s], amask[s], pe.detach(), sd, si_,
                                                   C, args, device, m2, sel_scores=ss,
                                                   sel_d_beh=beh[0] if beh else None,
                                                   target_ids=None if label_ids is None else label_ids[s])[0] if rec_on else 0.0
                        else:
                            lg, m2, sc = local_step(model, scorer, ids[s], args.grad_checkpoint)
                            pe = per_example_answer_loss(lg, targets[s], amask[s])
                            cred = 0.0
                            if rec_on:                         # mean-normalized + frac-capped credit: probe-valid
                                _, acc, _, _ = recovery_search(model, ids[s], amask[s], pe.detach(), m2, C,
                                                               args, device, frozen_edit_fn(sc, model.cfg),
                                                               target_ids=None if label_ids is None else label_ids[s])
                                cred = margin_credit(sc, m2, acc, model.cfg)
                        return pe.mean() + args.recovery_weight * cred
                    hh = ids.size(0) // 2
                    gn = grad_noise_probe(tuple((lambda s=s: gn_half(s)) for s in (slice(0, hh), slice(hh, 2 * hh))),
                                          hh, groups, gstate)
                    if run is not None:
                        run.log({"global_step": step + 1, **gn})
                if noscorer:
                    logits, mem = recency_step(model, ids, keep0) if recency else random_step(model, ids)
                    loss = vt_training_loss(per_example_answer_loss(logits, targets, amask).mean(),
                                            logits, ids, amask, tok.pad_id, args.vt_lm_loss, answer_weight)
                elif distill_on:
                    if args.scorer_mode == "semi":
                        loss, logits, _ = distill_step(model, twin, twin_opt, ids, amask, C, args, scorer=scorer,
                                                       feats=frozen_features(model, ids, "tokens"), target_ids=label_ids)
                    else:                                      # par: LocalScorer scores [B, T] distill listwise vs mass
                        tw = twin(ids)
                        twloss = per_example_answer_loss(tw, targets, amask).mean()
                        twin_opt.zero_grad(set_to_none=True); twloss.backward(); twin_opt.step()
                        mass = answer_attention_mass(twin, ids, amask, C)
                        keeps = mass.topk(model.cfg.mem_chunks, dim=1).indices * C
                        mem = replay(ids.size(0), mass.size(1), model.cfg, ids.device, decide_oracle(keeps, C))
                        feats = frozen_features(model, ids, "tokens")   # one lookup for backbone + scorer
                        logits = forward_parallel(model, ids, mem, embeddings=feats.flatten(1, 2))
                        sc = scorer(feats)
                        dloss = F.kl_div(torch.log_softmax(sc, -1),
                                         torch.softmax(mass / args.distill_temp, -1), reduction="batchmean")
                        loss = per_example_answer_loss(logits, targets, amask).mean() + args.distill_weight * dloss
                elif not rec_on and args.oracle_warmup:
                    loss, logits = warmup_loss(model, batch, ids, amask, C, device, args.grad_checkpoint, target_ids=label_ids)
                elif args.scorer_mode == "semi":
                    # behavior softmax is only consumed by IMMEDIATE recovery (the flush re-runs
                    # its own token_step); skip the extra no-grad scorer pass otherwise.
                    want_beh = scorer_ema is not None and rec_on and not args.recovery_defer
                    if rheads is not None:
                        if soft_on and args.anneal_head_weight:
                            grab = {}                          # harvest the training read's logw grad
                        logits, mem, sel_d, sel_ids, sel_scores, *beh, feats_r, h_r = token_step(
                            model, scorer, ids, args.grad_checkpoint, graphs, want_h=True,
                            sample_temp=evict_T, timers=timers, return_scores=True,
                            read_ste=args.read_ste and not soft_on, ste_centered=args.ste_centered,
                            detach_scorer_emb=args.detach_scorer_emb, anneal=anneal,
                            anneal_grab=grab, scorer_target=scorer_ema, return_behavior=want_beh)
                        if args.head_input_norm:               # unit-RMS view for every head path
                            h_r = h_r / h_r.norm(dim=-1, keepdim=True).clamp_min(1e-6) * h_r.size(-1) ** 0.5
                        store = rheads.summaries(summary_vectors(args.summary_source, scorer, feats_r, h_r))
                        if not args.head_nominate:
                            pm, tl = failure_inputs(logits.detach(), targets, amask)
                            rep = rheads.condition(store, mem.residents[:, -1], mem.valid[-1],
                                                   rheads.rep(h_r, pm, tl))
                    else:
                        logits, mem, sel_d, sel_ids, sel_scores, *beh = token_step(
                            model, scorer, ids, args.grad_checkpoint, graphs,
                            sample_temp=evict_T, timers=timers, return_scores=True,
                            read_ste=args.read_ste and not soft_on, ste_centered=args.ste_centered,
                            detach_scorer_emb=args.detach_scorer_emb, anneal=anneal,
                            scorer_target=scorer_ema, return_behavior=want_beh)
                    sel_d_beh = beh[0] if beh else None
                    policy = sel_d, sel_ids, mem
                    if sel_scores.numel():                    # scale/saturation telemetry on the ONLINE
                        ep_sel += scorer_telemetry(sel_scores, sel_d)   # scorer; E == 0 steps score nothing.
                                                              # Under --score-norm these are POST-normalization
                                                              # scores, so score_rms ~ 1 by construction (the
                                                              # runaway it was built to catch is now clamped,
                                                              # not merely observed).
                        ep_slates += sel_scores.size(0) * sel_scores.size(1)
                        if args.evict_explore_budget and evict_T > 0:
                            ep_expl += explore_measure(sel_scores, evict_T, args.score_norm)
                            ep_expl_n += 1
                        if soft_on:                           # the read's OWN bias, recomputed once
                            logw_a = anneal_logw(sel_scores.detach().permute(1, 0, 2), mem, model.cfg,
                                                 mem.residents.size(1), *anneal)   # for the omega
                            ep_om += torch.stack(anneal_omega_stats(logw_a, mem, model.cfg))
                            ep_om_n += 1                      # histogram AND the mass teacher below
                    per_ex = per_example_answer_loss(logits, targets, amask)
                    # Keep per_ex raw: recovery trigger, acceptance, and credit baseline are unweighted.
                    loss = vt_training_loss(per_ex.mean(), logits, ids, amask, tok.pad_id,
                                            args.vt_lm_loss, answer_weight)
                    if soft_on and sel_scores.numel() and (args.anneal_distill_weight
                                                           or args.anneal_head_weight):
                        mass_a = annealed_attention_mass(model, ids, amask, logw_a)   # ONE teacher,
                    if soft_on and args.anneal_distill_weight and sel_scores.numel() \
                            and mass_a is not None and bool(mass_a.sum() > 0):
                        # mass_a.sum() > 0 (2026-08-03 audit): an all-zero teacher (every answer
                        # in chunk 0, the lm_text shape) softmaxes to exactly UNIFORM and would
                        # actively flatten the scorer — gate it off instead
                        dkl = anneal_distill_loss(              # ... plus the mass teacher, which
                            sel_scores.permute(1, 0, 2), mem,   # reader compensation cannot kill
                            mass_a, args.anneal_distill_temp)
                        terms["anneal_distill"] = args.anneal_distill_weight * dkl
                        loss = loss + terms["anneal_distill"]
                        ep_dkl += dkl.detach(); ep_dkl_n += 1
                    if soft_on and args.anneal_head_weight and sel_scores.numel():
                        hkl, hbce, ghost_a = anneal_head_losses(
                            rheads, store, rep, mass_a, mem, amask, C,
                            model.cfg.window_chunks, args.anneal_distill_temp)
                        terms["anneal_head"] = args.anneal_head_weight * (hkl + hbce)
                        loss = loss + terms["anneal_head"]
                        ep_hkl += hkl.detach(); ep_hbce += hbce.detach(); ep_hd_n += 1
                    if rec_on and args.recovery_defer:
                        if args.head_decide:                  # v3: the calibrated trigger DECIDES; the
                            pm, _ = failure_inputs(logits.detach(), targets, amask)   # exploration floor is
                            with torch.no_grad():             # the independent teacher stream
                                z_s = position_reps(rheads, store, h_r, mem)
                                score, _ = nominate(rheads, trigger_features(
                                    rheads, z_s, store, mem, model.cfg.window_chunks), pm)
                            cap = args.recovery_max or max(1, int(ids.size(0) * args.recovery_frac))
                            gsel = torch.Generator().manual_seed(args.seed * 100003 + step)
                            if args.trigger_rule == "ucb":
                                if rstate.get("fit") is None:  # cold start = uniform prior: fire at cap
                                    fired = torch.randperm(ids.size(0), generator=gsel)[:cap]
                                else:
                                    rates = ucb_fire_rate(rstate["fit"], score.detach().cpu(), args.ucb_beta)
                                    fired = (torch.rand(ids.size(0), generator=gsel,
                                                        dtype=torch.float64) < rates).nonzero().flatten()
                            else:
                                fired = (score > rstate["tau"]).nonzero().flatten()
                            if fired.numel() > cap:           # safety valve, not the mechanism. UCB subsamples
                                fired = (fired[torch.randperm(fired.numel(), generator=gsel)[:cap]]
                                         if args.trigger_rule == "ucb"   # RANDOMLY (a g-independent thinning
                                         else fired[score[fired].topk(cap).indices])   # keeps propensities honest)
                            eps = args.explore_floor * args.explore_decay ** (hard_ep - 1)
                            rstate["exp_acc"] += ids.size(0) * eps
                            n_exp = int(rstate["exp_acc"]); rstate["exp_acc"] -= n_exp
                            pool = sorted(set(range(ids.size(0))) - set(fired.tolist()))
                            exp = random.sample(pool, min(n_exp, len(pool)))
                            rows = torch.cat([fired.cpu(), torch.tensor(exp, dtype=torch.long)])
                            if rows.numel():
                                flags = torch.zeros(rows.numel(), dtype=torch.bool)
                                flags[fired.numel():] = True
                                rbuf.append(recovery_item(ids[rows], amask[rows],
                                             [batch["needle_spans"][i] for i in rows.tolist()], flags,
                                             None if label_ids is None else label_ids[rows]))
                            ep_trig += int(fired.numel())
                        elif args.head_nominate:              # rank-under-budget: top-k by trigger score
                            pm, _ = failure_inputs(logits.detach(), targets, amask)
                            with torch.no_grad():
                                best, _ = nominate(rheads, position_reps(rheads, store, h_r, mem), pm)
                            cap = args.recovery_max or max(1, int(ids.size(0) * args.recovery_frac))
                            rows = best.topk(min(cap, best.numel())).indices.cpu()
                            rbuf.append(recovery_item(ids[rows], amask[rows],
                                         [batch["needle_spans"][i] for i in rows.tolist()],
                                         target_ids=None if label_ids is None else label_ids[rows]))
                            ep_trig += int(rows.numel())
                        else:
                            ep_trig += stash_recovery(rbuf, ids, amask, batch["needle_spans"], per_ex.detach(), args, label_ids)
                        rsteps += 1; rwin += ids.size(0)
                        if rsteps >= args.recovery_defer or last_batch:
                            if not diag_now:
                                # OOM hygiene (2026-08-19): consume the main
                                # graph BEFORE the flush so the exhaustive search's transient
                                # tiles never coexist with pending grad-checkpoint frames
                                # (the co-tenant OOMs landed exactly on the recompute).
                                # loss keeps its VALUE (detached) so every telemetry reader
                                # is untouched; the flush terms re-arm grad below. Gradients
                                # accumulate across the two backwards (zero_grad moved to
                                # step start), so clipping and the step see identical totals.
                                loss.backward()
                                loss = loss.detach()
                            if args.head_decide:              # audit cadence: force one sweep row when due
                                rstate["fl"] += 1
                                if args.audit_every and rstate["fl"] % args.audit_every == 0 \
                                        and not any(len(r) > 3 and bool(r[3].any()) for r in rbuf):
                                    taken = set(rows.tolist())            # rows stashed this step:
                                    pool = [i for i in range(ids.size(0))  # an audit row must not
                                            if i not in taken]             # duplicate one (2026-08-03
                                    j = random.choice(pool or list(range(ids.size(0))))   # audit)
                                    rbuf.append(recovery_item(ids[j:j + 1], amask[j:j + 1], [batch["needle_spans"][j]],
                                                 torch.ones(1, dtype=torch.bool),
                                                 None if label_ids is None else label_ids[j:j+1]))
                        if (rsteps >= args.recovery_defer or last_batch) and rbuf:
                            if args.head_nominate:            # one off-policy exploration row per flush
                                j = random.randrange(ids.size(0))
                                rbuf.append(recovery_item(ids[j:j + 1], amask[j:j + 1], [batch["needle_spans"][j]],
                                             target_ids=None if label_ids is None else label_ids[j:j+1]))
                            t_fl = time.perf_counter() if timers is not None else None
                            L_rec, L_corr, L_conf, n_conf, nr, red, ntrue, nbuf, alive, L_hd, hm = flush_recovery(
                                model, scorer, rbuf, args, C, device, rwin, rescore, rheads, rstate,
                                sample_temp=evict_T, scorer_target=scorer_ema,
                                quest_acc=None if anneal is not None else quest_acc)  # soft-phase
                                # 'evictions' are still readable; shadow labels would be meaningless
                            _tock(timers, "flush", t_fl) if t_fl is not None else None
                            terms.update(recovery=args.recovery_weight * L_rec,
                                         retrieval=args.retrieve_weight * L_hd,
                                         corrected=args.corrected_weight * L_corr,
                                         confirmation=args.confirm_weight * L_conf)
                            loss = loss + terms["recovery"] + terms["retrieval"] \
                                + terms["corrected"] + terms["confirmation"]
                            ep_rec += nr; ep_red += red; ep_true += ntrue
                            ep_buf += nbuf; ep_alive += alive; ep_conf += n_conf
                            if hm is not None:
                                ep_h1 += hm["head_top1"] * hm["head_skill_events"]
                                ep_h4 += hm["head_top4"] * hm["head_skill_events"]
                                ep_auc += hm["head_rank_auc"] * hm["head_auc_events"]
                                ep_chance += hm["head_chance"] * hm["head_skill_events"]
                                ep_hsk += hm["head_skill_events"]; ep_hauc += hm["head_auc_events"]
                                ep_hev += hm["head_events"]
                                trig_s.append(hm["trigger_scores"].cpu()); trig_l.append(hm["trigger_labels"].cpu())
                                marg_s.append(hm["margin_scores"].cpu())
                                ep_sweep += hm["sweep_rows"]; ep_flush += hm["flush_rows"]
                                ep_plan += hm["plan_candidates"]
                                ep_acc_sweep += hm["accepted_sweep"]; ep_acc_prop += hm["accepted_proposal"]
                                ep_credit_n += hm["occurrences"]; ep_credit_real += hm["realized"]
                                ep_credit_p += hm["pdrop_sum"]; ep_credit_rank += hm["rank_sum"]
                                ep_credit_margin += hm["margin_sum"]
                                ep_credit_pair += hm["pairwise_sum"]
                                ep_credit_victim += hm["victim_pdrop_sum"]
                                ep_credit_adv += hm["advantage_sum"]
                                ep_hpos += hm["head_positive_candidates"]
                                for k in ep_cf:
                                    ep_cf[k] += hm.get(k, 0)
                        if rsteps >= args.recovery_defer or last_batch:
                            rsteps = rwin = 0
                    elif rec_on:
                        truth = oracle_keep_from_spans(batch["needle_spans"], C, device)
                        ev = {}
                        pf = (lambda fp: propose_plan(rheads, store, rep, fp, C, args.retrieve_propose)) \
                            if rheads is not None and args.retrieve_propose else None
                        ff = candidate_features(model, ids, logits, amask, target_ids=label_ids) if use_filter and pf is None else None
                        L_rec, nt, nr, red, ntrue = recovery_credit(model, ids, amask, per_ex.detach(), sel_d, sel_ids,
                                                                    C, args, device, mem, needle_starts=truth,
                                                                    filter_feats=ff, rescore=rescore,
                                                                    events=ev, propose_fn=pf,
                                                                    sel_scores=sel_scores, sel_d_beh=sel_d_beh,
                                                                    target_ids=label_ids)
                        terms["recovery"] = args.recovery_weight * L_rec
                        loss = loss + terms["recovery"]
                        if rheads is not None:
                            L_nce, L_trig, hm = retrieval_losses(
                                rheads, store, rep, ev, C, ids.size(0), device,
                                residents=mem.residents[:, -1],
                                valid=mem.valid[-1][None].expand(ids.size(0), -1))
                            terms["retrieval"] = args.retrieve_weight * (L_nce + L_trig)
                            loss = loss + terms["retrieval"]
                            ep_h1 += hm["head_top1"] * hm["head_skill_events"]
                            ep_h4 += hm["head_top4"] * hm["head_skill_events"]
                            ep_auc += hm["head_rank_auc"] * hm["head_auc_events"]
                            ep_chance += hm["head_chance"] * hm["head_skill_events"]
                            ep_hsk += hm["head_skill_events"]; ep_hauc += hm["head_auc_events"]
                            ep_hev += hm["head_events"]
                            ep_hpos += hm["head_positive_candidates"]
                            trig_s.append(hm["trigger_scores"].cpu()); trig_l.append(hm["trigger_labels"].cpu())
                            marg_s.append(hm["margin_scores"].cpu())
                        for k in ep_cf:
                            ep_cf[k] += ev.get("candidate_diag", {}).get(k, ev.get("credit_diag", {}).get(k, 0))
                        ep_trig += nt; ep_rec += nr; ep_red += red; ep_true += ntrue
                else:
                    logits, mem, scores = local_step(model, scorer, ids, args.grad_checkpoint)
                    per_ex = per_example_answer_loss(logits, targets, amask)
                    loss = vt_training_loss(per_ex.mean(), logits, ids, amask, tok.pad_id,
                                            args.vt_lm_loss, answer_weight)
                    if rec_on:
                        truth = oracle_keep_from_spans(batch["needle_spans"], C, device)
                        ff = candidate_features(model, ids, logits, amask, target_ids=label_ids) if use_filter else None
                        ev = {}
                        nt, accepted, ntrue, red = recovery_search(model, ids, amask, per_ex.detach(), mem, C,
                                                                   args, device, frozen_edit_fn(scores, model.cfg),
                                                                   needle_starts=truth, filter_feats=ff, events=ev,
                                                                   target_ids=label_ids)
                        terms["recovery"] = args.recovery_weight * margin_credit(scores, mem, accepted, model.cfg)
                        loss = loss + terms["recovery"]
                        ep_trig += nt; ep_rec += len({b for b, _, _ in accepted}); ep_red += red; ep_true += ntrue
                        for k in ep_cf:
                            ep_cf[k] += ev.get("candidate_diag", {}).get(k, 0)
                aux = sum(terms.values(), loss.new_zeros(()))
                values = {"train/loss_base": loss - aux,
                          "train/loss_recovery_weighted": terms.get("recovery", aux.new_zeros(())),
                          "train/loss_retrieval_weighted": terms.get("retrieval", aux.new_zeros(())),
                          "train/loss_corrected_weighted": terms.get("corrected", aux.new_zeros(())),
                          "train/loss_confirmation_weighted": terms.get("confirmation", aux.new_zeros(())),
                          "train/loss_total": loss}
                for k, v in values.items(): ep_terms[k].append(v.detach())
                if diag_now and policy is not None:
                    for k, v in policy_diagnostics(*policy, C, evict_T, model.cfg.ste_temp).items():
                        ep_diag.setdefault(k, []).append(v)
                    # gradient probe gated separately (2026-08-23): autograd.grad(retain_graph=True)
                    # through the compiled flex backward is a hard error (donated buffers) — every
                    # khopserve learned row died on its FIRST hard-phase diagnostic step. The
                    # no-grad policy telemetry above is safe everywhere.
                    if args.diag_grads:
                        for k, v in scorer_gradient_diagnostics(
                                values["train/loss_base"], terms.get("recovery"), scorer.parameters()).items():
                            ep_diag.setdefault(k, []).append(v.detach())
                t_bw = time.perf_counter() if timers is not None else None
                if loss.requires_grad:                        # under the flush split the main
                    loss.backward()                           # graph is already consumed; this
                                                              # backwards the flush terms only
                if grab and grab.get("logw") is not None and grab["logw"].grad is not None \
                        and ghost_a is not None and mass_a is not None:
                    with torch.no_grad():                     # the A_c ablation, LOGGED never trained:
                        # -dL/dlog w summed over query chunks is the exact keep-advantage; does
                        # it rank ghosts like the mass teacher? FULLY BATCHED, zero host syncs:
                        # the per-row python loop this replaces cost 2.7x epoch time under
                        # co-tenancy (~250 GPU syncs/batch; measured 447s vs 165s soft epochs,
                        # 2026-08-03). Accumulators become 0-dim device tensors on first add
                        # and convert once at epoch logging. Per-row pearson over each row's
                        # ghost entries (pooling rows would let scale differences fake or hide
                        # the relation), masked-mean form.
                        A = -grab["logw"].grad.sum(1)
                        mg = mass_a * ghost_a
                        ok = ghost_a.any(-1) & (mg.sum(-1) > 0)
                        am = mg.argmax(-1)                    # mass is >= 0 and zero off-ghost,
                        aa = A.masked_fill(~ghost_a, -float("inf")).argmax(-1)   # so argmax = top ghost
                        ep_ac_agree = ep_ac_agree + ((am == aa) & ok).sum()
                        ep_ac_n = ep_ac_n + ok.sum()
                        n_g = ghost_a.sum(-1).clamp(min=1)
                        xd = (mg - ((mg * ghost_a).sum(-1) / n_g)[:, None]) * ghost_a
                        yd = (A - ((A * ghost_a).sum(-1) / n_g)[:, None]) * ghost_a
                        vx, vy = xd.pow(2).sum(-1), yd.pow(2).sum(-1)
                        valid = ok & (ghost_a.sum(-1) > 2) & (vx > 0) & (vy > 0)
                        corr = ((xd * yd).sum(-1) / (vx * vy).sqrt().clamp(min=1e-12)).nan_to_num(0.0)
                        ep_ac_corr = ep_ac_corr + (corr * valid).sum()
                        ep_ac_corr_n = ep_ac_corr_n + valid.sum()
                if diag_now:
                    gm = parameter_norm(model.parameters(), True); gs = parameter_norm(scorer.parameters(), True)
                    gr = parameter_norm(rheads.parameters(), True) if rheads is not None else gm.new_zeros(())
                    pm = parameter_norm(model.parameters()); ps = parameter_norm(scorer.parameters())
                    pr = parameter_norm(rheads.parameters()) if rheads is not None else pm.new_zeros(())
                gn, gn_s = clip_gradients(model, scorer, args.split_opt, args.grad_clip, scorer_clip)
                if gn is None and diag_now:                       # clipping disabled: report the raw norm
                    gn = gm if args.split_opt else (gm.square() + gs.square()).sqrt()
                if diag_now:
                    scale = ((args.grad_clip / gn.clamp_min(args.grad_clip)).clamp(max=1)
                             if args.grad_clip > 0 else gn.new_ones(()))
                    s_scale = scale if gn_s is None else (scorer_clip / gn_s.clamp_min(scorer_clip)).clamp(max=1)
                    stats = {"grad/model": gm, "grad/scorer": gs, "grad/retrieval": gr,
                             "grad/all": (gm.square() + gs.square() + gr.square()).sqrt(),
                             "grad/model_postclip": gm * scale, "grad/scorer_postclip": gs * s_scale,
                             "grad/model_to_param": gm / pm.clamp_min(1e-12),
                             "grad/scorer_to_param": gs / ps.clamp_min(1e-12),
                             "grad/retrieval_to_param": gr / pr.clamp_min(1e-12),
                             "grad/clip_input": gn, "grad/clip_scale": scale,
                             **({} if gn_s is None else {"grad/scorer_clip_input": gn_s,
                                                         "grad/scorer_clip_scale": s_scale})}
                    for k, v in stats.items(): ep_diag.setdefault(k, []).append(v.detach())
                for o in opts: o.step()
                step += 1
                if scorer_ema is not None:                     # phi-bar trails phi after EVERY step:
                    with torch.no_grad():                      # theta_bar += (1 - decay) * (theta - theta_bar).
                        for p_t, p in zip(scorer_ema.parameters(), scorer.parameters()):
                            p_t.lerp_(p, 1 - args.scorer_ema_decay)
                        for b_t, b in zip(scorer_ema.buffers(), scorer.buffers()):
                            if b_t.is_floating_point():        # TokenScorer has no buffers; robustness only
                                b_t.lerp_(b, 1 - args.scorer_ema_decay)
                            else:
                                b_t.copy_(b)
                _tock(timers, "backward", t_bw) if t_bw is not None else None
                ep_loss += loss.detach()
                tr_counts += answer_counts_gpu(logits.detach(), targets, amask)
                if bi % 25 == 0 or last_batch:            # postfix syncs on loss: 1/25th cadence
                    bar.set_postfix(loss=f"{loss.item():.3f}")
            ep_loss = float(ep_loss); tr_counts = tr_counts.tolist()   # the epoch-end sync
            dt = time.time() - t0
            mem_gb = peak_mem_gb(device)
            t_ev = time.perf_counter() if timers is not None else None
            scorer.eval()
            mask_fn = build_mask_fn()
            val = evaluate(model, val_loader, device, mask_fn, oracle=args.oracle_membership,
                           null_id=tok.stoi.get("~") if args.task == "khop" else None)
            target = language = None
            if target_loader is not None:                     # fixed final task; RNG preserved so training is unchanged
                with preserve_rng():
                    target = evaluate(model, target_loader, device, mask_fn, oracle=args.oracle_membership)
            if language_loader is not None:                   # plain-prose LM loss under the bounded read
                with preserve_rng():
                    language = evaluate(model, language_loader, device, mask_fn, oracle=args.oracle_membership)
            anneal_metrics = {}                               # val/* stays the HARD eval all through the
            if soft_on:                                       # anneal; soft_exact is logged BESIDE it, so
                om = (ep_om / max(ep_om_n, 1)).tolist()       # curriculum gates stay conservative
                anneal_metrics = {"train/anneal_lambda": anneal[0], "train/anneal_tau": anneal[1],
                                  "train/anneal_gain": anneal[3],
                                  "train/anneal_omega_resident": om[0], "train/anneal_omega_ghost": om[1],
                                  **({"train/anneal_support": anneal[4]} if anneal[4] is not None else {}),
                                  **({"train/anneal_distill_kl": float(ep_dkl / max(ep_dkl_n, 1))}
                                     if args.anneal_distill_weight else {}),
                                  **({"train/anneal_head_kl": float(ep_hkl / max(ep_hd_n, 1)),
                                      "train/anneal_head_bce": float(ep_hbce / max(ep_hd_n, 1)),
                                      # tensor accumulators; ONE host sync per epoch, here
                                      "train/anneal_head_ac_agree": float(ep_ac_agree) / max(float(ep_ac_n), 1.0),
                                      "train/anneal_head_ac_corr": float(ep_ac_corr) / max(float(ep_ac_corr_n), 1.0)}
                                     if args.anneal_head_weight else {})}
                if args.anneal_soft_eval:                     # opt-in second eval pass (soft read)
                    anneal_metrics.update(evaluate_annealed(
                        model, scorer_ema or scorer, val_loader, device, anneal, return_metrics=True))
            task_stage = cur.is_task_stage if cur is not None else args.task != "lm_text"
            if not task_stage:                                # no needles: retention metrics undefined;
                loc = {k: 0.0 for k in ("needle_memory", "needle_window", "needle_lost",
                                        "acc_memory", "acc_window", "acc_lost")}   # gate falls to
            else:                                             # stage-max-epochs force-advance pacing
                loc = needle_locality(model, val_ds, device, args.locality_examples, mask_fn,
                                      oracle=args.oracle_membership)
                # oracle= (2026-08-03 audit): the ceiling arm's locality metrics must describe
                # the FORCED membership it trains and evals under, not the untrained scorer —
                # the same class of gap as the generation wiring fixed the same day
            probe = (train_retention_probe(train_loader.dataset, model, device,
                                           args.stage_probe_examples, mask_fn)
                     if cur is not None and task_stage and args.train_retention_gate else {})
            if not rec_on and args.oracle_warmup:
                oloc = needle_locality(model, val_ds, device, args.locality_examples, mask_fn, oracle=True)
                loc.update({f"oracle_{k}": v for k, v in oloc.items()})
            if not recency:                                   # FIFO diagnostic (no needles needed) -> val/recency_overlap
                loc.update(recency_overlap(model, val_ds, device, args.locality_examples, mask_fn))
            _tock(timers, "eval", t_ev) if t_ev is not None else None
            scorer.train()
            red_avg = ep_red / max(ep_rec, 1)
            rr = ep_trig / max(n_train, 1)
            if args.recovery_liveness_epochs and rec_on and anneal is None \
                    and ep_cf["searched"] > 0:
                # a starvation epoch = an epoch where candidates were actually SEARCHED and
                # nothing was accepted (2026-08-24 matched postmortem: at M=14 copyjoin's early
                # rungs are fully resident — empty plans, nothing searchable — and the rank
                # branch's += n_train read that as 25 epochs of starvation, executing every
                # healthy copyjoin SSA row at hard-epoch 25. Searching nothing is not starvation.)
                live_hard_epochs += 1
                live_searched += ep_cf["searched"]
                live_accepted += ep_rec
                if live_hard_epochs >= args.recovery_liveness_epochs and live_accepted == 0 \
                        and live_searched > 0:
                    raise RuntimeError(
                        f"recovery STARVED: {live_hard_epochs} hard-phase epochs with recovery on, "
                        f"rows searched, and zero acceptances — the estimator is dead (rounds 1+2 "
                        f"failure class). Check the acceptance path before burning the budget "
                        f"(--recovery-liveness-epochs 0 disables).")
            stage_metrics = {}
            if cur is not None:
                # --curriculum-evict gates on val metrics (not acc_memory: that scores whatever
                # memory holds, so it stays high while a FIFO-collapsed scorer coasts through
                # easy stages). --stage-gate-metric picks which val key.
                task_metric = (val[args.stage_gate_metric]
                               if args.curriculum_evict or args.stage_gate_source == "validation"
                               else probe.get("chunk_recall", loc["acc_memory"]))
                language_cap = args.language_stage_epochs or args.stage_max_epochs
                cap, patience = ((args.stage_max_epochs, args.stage_gate_patience) if task_stage
                                 else (language_cap, 1))
                if cur.budgets is not None:                   # short curriculum: per-stage caps; the final stage has none
                    cap = None if cur.final else cur.budgets[cur.stage]
                metric = task_metric if task_stage else float("-inf")
                hit_streak = 0 if cur.final else cur.gate_hits + 1 if metric >= cur.gate else 0
                stage_epoch = cur.epochs_here + 1
                stage_metrics = {"train/stage": cur.stage, "train/stage_len": cur.length,
                                 "train/stage_epoch": stage_epoch,
                                 "train/stage_gate_metric": task_metric if task_stage else 0.0,
                                 "train/stage_gate_streak": hit_streak,
                                 "train/stage_cap": fixed_k or cap or 0,   # fixed mode: K IS the cap
                                 "train/task_stage": float(task_stage),
                                 "train/probe_chunk_recall": probe.get("chunk_recall", 0.0),
                                 "train/probe_all_available": probe.get("all_available", 0.0),
                                 "train/probe_required_chunks": probe.get("required_chunks", 0)}
                if fixed_k:                           # fixed: the gate is telemetry, the clock advances
                    stage_metrics["train/stage_would_advance"] = float(hit_streak >= patience)
                    adv, forced = cur.advance_scheduled(fixed_k, metric), False
                else:
                    adv, forced = cur.advance_if(metric, cap, patience)
                stage_metrics.update({"train/stage_advanced": float(adv),
                                      "train/stage_forced": float(forced),
                                      "train/stage_epochs_saved": cap - stage_epoch if adv and not forced and not fixed_k else 0,
                                      "train/global_epochs_remaining": args.epochs - epoch})
                if adv:
                    train_loader, val_loader, val_ds = stage_loaders(cfg, cur.overrides, cur.stage, tok, args.batch_size, args.seed)
                    if cur.final:
                        stage_metrics["train/final_budget_epochs"] = args.epochs - epoch
                    print(f"stage -> {cur.stage} ({cur.length} tokens)"
                          + (" [SCHEDULED]" if fixed_k else
                             (" [FORCED by stage cap]" if forced else " [gate passed]")))
            n_batches = max(len(train_loader), 1)
            diagnostics = {**bank_means(ep_terms), **bank_means(ep_diag)}
            sel_metrics = (dict(zip(SCORER_TELEMETRY_KEYS, (ep_sel / ep_slates).tolist()))
                           if ep_slates else {})    # ONE sync per epoch; absent when no step evicted
            language_metrics = ({"train/ppl": math.exp(diagnostics["train/loss_base"])}
                                if not task_stage else {})
            fit = rstate.get("fit") if rstate is not None else None
            fit_metrics = ({"train/fit_slope": fit["a"], "train/fit_bias": fit["b"],
                            "train/fit_cov_trace": float(fit["Hinv"].trace())} if fit is not None else {})
            has_truth = ep_cf["truth_rows"] > 0
            tm = ep_cf["true_rel_sum"] / max(ep_cf["true_n"], 1)
            fm = ep_cf["false_rel_sum"] / max(ep_cf["false_n"], 1)
            cf_metrics = {
                "train/cf_candidates_per_row": ep_cf["searched"] / max(ep_cf["rows"], 1),
                "train/cf_passing_per_row": ep_cf["passing"] / max(ep_cf["rows"], 1),
                "train/cf_positive_row_rate": ep_cf["positive_rows"] / max(ep_cf["rows"], 1),
                "train/cf_multi_positive_row_rate": ep_cf["multi_rows"] / max(ep_cf["rows"], 1),
                "train/cf_diffuse_row_rate": ep_cf["diffuse_rows"] / max(ep_cf["rows"], 1),
                "train/cf_secondary_per_positive_row": ep_cf["secondary"] / max(ep_cf["positive_rows"], 1),
                "train/cf_pass_precision": ep_cf["true_passing"] / max(ep_cf["passing"], 1) if has_truth else float("nan"),
                "train/cf_pass_recall_searchable": ep_cf["true_passing"] / max(ep_cf["true_searchable"], 1)
                if has_truth else float("nan"),
                "train/rank_rows": ep_cf["rank_rows"],
                "train/rank_cands": ep_cf["rank_cands"],
                "train/rank_loss": ep_cf["rank_loss_sum"] / max(ep_cf["rank_rows"], 1),
                "train/cf_best_recall_searchable": ep_cf["best_true"] / max(ep_cf["true_searchable"], 1)
                if has_truth else float("nan"),
                "train/cf_true_relative_improvement": tm if has_truth else float("nan"),
                "train/cf_true_relative_improvement_std":
                    math.sqrt(max(ep_cf["true_rel_sq"] / max(ep_cf["true_n"], 1) - tm * tm, 0))
                    if has_truth else float("nan"),
                "train/cf_false_relative_improvement": fm if has_truth else float("nan"),
                "train/cf_false_relative_improvement_std":
                    math.sqrt(max(ep_cf["false_rel_sq"] / max(ep_cf["false_n"], 1) - fm * fm, 0))
                    if has_truth else float("nan"),
                "train/recovery_positive_candidates": ep_cf["accepted_candidates"],
                "train/positives_per_recovered_row": ep_cf["accepted_candidates"] / max(ep_cf["accepted_rows"], 1),
                "train/head_positive_candidates": ep_hpos,
                "train/head_positives_per_event": ep_hpos / max(ep_hev, 1)}
            quest_m = {}
            if quest_acc is not None:
                from experiments.quest_shadow import epoch_metrics
                quest_m = epoch_metrics(quest_acc)
            if target is not None:
                print(f"final_target_exact={target['exact']:.4f} final_target_loss={target['loss']:.4f}", flush=True)
            if language is not None:
                print(f"language_loss={language['loss']:.4f}", flush=True)
            if run is not None:
                run.log({"global_step": step, "epoch": epoch, "val/loss": val["loss"], "val/token_acc": val["token_acc"],
                         "val/exact": val["exact"], "val/token_acc_live": val["token_acc_live"],
                         **({f"val_target/{k}": v for k, v in target.items()} if target is not None else {}),
                         **({"val_language/loss": language["loss"], "val_language/ppl": math.exp(language["loss"])} if language is not None else {}),
                         **({"val/ppl": math.exp(val["loss"])} if not task_stage else {}),
                         "train/loss_epoch": ep_loss / n_batches,
                         "train/token_acc": tr_counts[0] / max(tr_counts[1], 1),
                         "train/exact": tr_counts[2] / max(tr_counts[3], 1),
                         "train/recovery_on": float(rec_on), "train/rr": rr,
                         "train/distill_on": float(distill_on), **stage_metrics, **cf_metrics,
                         "train/triggered": ep_trig, "train/recovered": ep_rec, "train/mean_reduction": red_avg,
                         "train/cstar_precision": ep_true / max(ep_rec, 1),
                         "train/cstar_has_labels": float(task_stage),
                         "train/rec_selfheal": 1.0 - ep_alive / ep_buf if ep_buf else 0.0,
                         "train/recovery_buffered": ep_buf, "train/recovery_alive": ep_alive,
                         "train/recovery_accept_rate": ep_rec / max(ep_alive, 1),
                         "train/sweep_rate": ep_sweep / max(ep_flush, 1),
                         "train/plan_candidates_per_row": ep_plan / max(ep_flush, 1),
                         "train/sweep_accept_rate": ep_acc_sweep / max(ep_sweep, 1),
                         "train/proposal_accept_rate": ep_acc_prop / max(ep_flush - ep_sweep, 1),
                         "train/credit_occurrences": ep_credit_n,
                         "train/credit_realized_rate": ep_credit_real / max(ep_credit_n, 1),
                         "train/credit_drop_prob": ep_credit_p / max(ep_credit_n, 1),
                         "train/credit_drop_rank": ep_credit_rank / max(ep_credit_n, 1),
                         "train/credit_drop_margin": ep_credit_margin / max(ep_credit_n, 1),
                         "train/credit_pairwise_loss": ep_credit_pair / max(ep_credit_real, 1),
                         "train/credit_victim_drop_prob": ep_credit_victim / max(ep_credit_real, 1),
                         "train/credit_relative_advantage": ep_credit_adv / max(ep_rec, 1),
                         "train/head_top1": ep_h1 / max(ep_hsk, 1), "train/head_top4": ep_h4 / max(ep_hsk, 1),
                         # skill instruments (2026-08-03 set-size artifact): chance = the top-1 a
                         # RANDOM head scores on these events (positives/candidates); lift = top1
                         # over that floor; rank_auc is set-size-invariant, 0.5 = chance always.
                         # SWEEP rows only (proposal rows self-fulfil), NaN AUC events skipped.
                         "train/head_rank_auc": ep_auc / max(ep_hauc, 1),
                         "train/head_chance": ep_chance / max(ep_hsk, 1),
                         "train/head_top1_lift": (ep_h1 / max(ep_hsk, 1))
                                                 / max(ep_chance / max(ep_hsk, 1), 1e-9),
                         "train/head_events": ep_hev, "train/head_skill_events": ep_hsk,
                         "train/trigger_auc": rank_auc(torch.cat(trig_s), torch.cat(trig_l)) if trig_s else float("nan"),
                         "train/margin_auc": rank_auc(torch.cat(marg_s), torch.cat(trig_l)) if marg_s else float("nan"),
                         "train/epoch_time": dt, "train/tokens_per_s": ep_tokens / dt,
                         "train/peak_mem_gb": mem_gb, "train/cur_mem_gb": cur_mem_gb(device),
                         "train/evict_temp": evict_T, "train/lr": opt.param_groups[0]["lr"],
                         "train/explore_measured": float(ep_expl / ep_expl_n) if ep_expl_n else 0.0,
                         "train/explore_target": expl_tgt if expl_tgt is not None else 0.0,
                         # fire_p50 = the fitted curve's 0.5-crossover; a DIAGNOSTIC location,
                         # not a gate. Under --trigger-rule ucb firing is Bernoulli(rate),
                         # never a tau threshold (rr is the realized fire fraction). tau only
                         # gates the legacy prob/precision rules.
                         **({"train/fire_p50": min(rstate["tau"], 1e9), "train/trust": rstate["trust"],
                             "train/fit_n": len(rstate["pairs"]), "train/confirmed": ep_conf}
                            if rstate is not None else {}),
                         **fit_metrics, **language_metrics, **diagnostics, **sel_metrics, **anneal_metrics,
                         **({f"time/{k}": v for k, v in timers.items()} if timers else {}),
                         **quest_m,
                         **{f"val/{k}": v for k, v in loc.items()}})
            if args.evict_explore_budget and not soft_on:
                cur_meas = float(ep_expl / ep_expl_n) if ep_expl_n else float("nan")
                print(f"  explore: T={evict_T:.3f} measured={cur_meas:.2f} target={expl_tgt:.2f}")
            print(f"epoch={epoch} rec={'on ' if rec_on else 'off'} "
                  f"train_loss={ep_loss / n_batches:.4f} train_exact={tr_counts[2] / max(tr_counts[3], 1):.4f} "
                  f"val_loss={val['loss']:.4f} "
                  f"val_token_acc={val['token_acc']:.4f} val_exact={val['exact']:.4f} "
                  f"needle[mem/win/lost]={loc['needle_memory']:.2f}/{loc['needle_window']:.2f}/{loc['needle_lost']:.2f} "
                  f"acc[mem/win/lost]={loc['acc_memory']:.2f}/{loc['acc_window']:.2f}/{loc['acc_lost']:.2f} "
                  f"rec[trig/rec/red]={ep_trig}/{ep_rec}/{red_avg:.2f} cstar_prec={ep_true / max(ep_rec, 1):.2f} "
                  f"rr={rr:.3f} "
                  + (f"quest[top1/auc/trig]={quest_m.get('train/quest_top1', float('nan')):.2f}/"
                     f"{quest_m.get('train/quest_auc', float('nan')):.2f}/"
                     f"{quest_m.get('train/quest_trigger_auc', float('nan')):.2f} " if quest_m else "")
                  + (f"anneal_lambda={anneal[0]:.3f} anneal_tau={anneal[1]:.4f} "
                     f"omega[res/ghost]={anneal_metrics['train/anneal_omega_resident']:.2f}/"
                     f"{anneal_metrics['train/anneal_omega_ghost']:.2f} "
                     + (f"soft_exact={anneal_metrics['val/soft_exact']:.4f} "
                        f"soft_token_acc={anneal_metrics['val/soft_token_acc']:.4f} "
                        f"soft_loss={anneal_metrics['val/soft_loss']:.4f} "
                        if "val/soft_exact" in anneal_metrics else "")
                     + (f"distill_kl={anneal_metrics['train/anneal_distill_kl']:.4f} "
                        if "train/anneal_distill_kl" in anneal_metrics else "")
                     + (f"head_kl={anneal_metrics['train/anneal_head_kl']:.4f} "
                        f"ac_agree={anneal_metrics['train/anneal_head_ac_agree']:.2f} "
                        if "train/anneal_head_kl" in anneal_metrics else "") if soft_on else "")
                  + (f"recov_ovlp={loc['recency_overlap']:.2f} " if 'recency_overlap' in loc else "")
                  + (f"fire_p50={min(rstate['tau'], 1e9):.2f} trust={rstate['trust']:.2f} " if rstate is not None else "")
                  + f"epoch_s={dt:.1f}"
                  + ((" time[" + " ".join(f"{k}={v:.1f}" for k, v in sorted(timers.items())) + "]")
                     if timers else "")
                  + (f" oracle_acc_mem={loc['oracle_acc_memory']:.2f}" if "oracle_acc_memory" in loc else ""))
            tooth = saw.observe(epoch, anneal_metrics.get("val/soft_exact"), val["exact"])
            if tooth is not None:
                if run is not None:
                    run.log({"global_step": step, "train/anneal_tooth": saw.teeth,
                             "train/anneal_tooth_start": tooth[0], "train/anneal_tooth_end": tooth[1]})
                print(f"sawtooth restart {saw.teeth}: soft read re-enters at the ramp midpoint for "
                      f"epochs {tooth[0]}..{tooth[1]} (last soft_exact "
                      f"{saw.last_soft:.3f}, hard {val['exact']:.3f})")
            # fixed mode never stops early: comparable arms must spend the whole budget
            if args.stop_at_exact > 0 and args.stage_schedule == "gated" \
                    and (cur is None or cur.final) and not soft_on:
                # not soft_on (2026-08-03 audit): stopping inside the soft phase would ship a
                # model with ZERO hard epochs, voiding the pre-committed hard fraction
                stop_hits = stop_hits + 1 if val["exact"] >= args.stop_at_exact else 0
                if stop_hits >= args.stop_patience:
                    if run is not None:
                        run.log({"global_step": step, "train/early_stop_epoch": epoch})
                    print(f"early stop at epoch {epoch}: val_exact >= {args.stop_at_exact} for {args.stop_patience} consecutive epochs")
                    early_stop = True
            training_complete = early_stop or epoch == args.epochs
            why = stop_requested() or (f"--exit-after-epoch {epoch}" if epoch == args.exit_after_epoch else None)
            if rpath is not None and (isinstance(run, CheckpointedRun) or early_stop
                                      or (args.ckpt_every and epoch % args.ckpt_every == 0) or why):
                checkpoint(epoch, training_complete=training_complete)
            if why:
                finish_preempted(run, why)
            if early_stop:
                break
        if mask_fn is None:                                    # resumed at/after the last epoch
            mask_fn = build_mask_fn()

        # once, on the trained model: AR exact + decode latency as its own timed benchmark
        scorer.eval()
        t_gen = time.time()
        gstats = {}
        gen = 0.0 if args.task == "lm_text" or (args.task == "mqar" and not atomic_mqar(cfg)) else \
            evaluate_generation(model, val_ds, tok, device, args.generation_examples, mask_fn,
                                oracle=args.oracle_membership, stats=gstats)
        t_gen = time.time() - t_gen
        pos = gstats.get("pos_hit", 0) / max(gstats.get("pos_n", 0), 1)
        live = gstats.get("live_hit", 0) / max(gstats.get("live_n", 0), 1)
        if run is not None:
            run.log({"global_step": step, "final/generation_exact": gen,
                     "final/generation_pos_acc": pos, "final/generation_pos_acc_live": live,
                     "final/generation_time_s": t_gen})
        print(f"final_generation_exact={gen:.4f} final_generation_pos_acc={pos:.4f} "
              f"pos_acc_live={live:.4f} ({args.generation_examples} examples, {t_gen:.1f}s)")

        if args.lm_samples:
            model.eval()                                      # lm_text skips the gen eval above
            from needle_task.data import _lm_corpus, _lm_vt_docs
            from needle_task.ssa_parallel import forward_parallel, n_chunks
            from needle_task.train import log_lm_samples, sample_lm
            docs = (_lm_vt_docs(args.text_path, "val", args.lm_min_doc_chars)
                    if args.lm_split_docs else _lm_corpus(args.text_path))
            st = {"mem": None}                                # membership: rebuilt per prompt and

            def _step(ids, fresh=False):                      # whenever a decode step opens a chunk
                if fresh or n_chunks(ids.size(1), model.cfg.chunk_size) > st["mem"].residents.size(1):
                    st["mem"] = mask_fn(ids)
                return forward_parallel(model, ids, st["mem"])

            log_lm_samples(sample_lm(_step, docs, tok, device, args.lm_samples,
                                     args.lm_sample_prompt, args.lm_sample_chars,
                                     args.lm_sample_temp), run, step)

        # mixed-chain alias runs: the pooled final eval mixes 1-hop with 3-hop examples, so it is
        # not a fixed-depth number — re-run generation at each FIXED chain length on never-seen
        # data (train split at seed+7777, the khop_per_k convention)
        if args.task == "alias_chain" and isinstance(cfg.chain_length, tuple):
            from dataclasses import replace
            for v in range(1, cfg.chain_length[1] + 1):
                ccfg = replace(cfg, chain_length=v, seed=cfg.seed + 7777,
                               train_examples=args.generation_examples)
                cst = {}
                cgen = evaluate_generation(model, NeedleDataset(ccfg, "train", tok), tok, device,
                                           args.generation_examples, mask_fn,
                                           oracle=args.oracle_membership, stats=cst)
                clive = cst.get("live_hit", 0) / max(cst.get("live_n", 0), 1)
                if run is not None:
                    run.log({"global_step": step, f"final/chain{v}_exact": cgen,
                             f"final/chain{v}_pos_acc_live": clive})
                print(f"final_chain{v}_exact={cgen:.4f} pos_acc_live={clive:.4f}")

        if args.save_dir:
            out = Path(args.save_dir); out.mkdir(parents=True, exist_ok=True)
            path = out / f"{args.wandb_name or time.strftime('run-%Y%m%d-%H%M%S')}.pt"
            # trigger_calibration: the logit -> P(accept) map (+ its 2x2 Laplace covariance) fitted
            # from this run's independently verified outcomes. The heads SHIP at deployment
            # and a trigger head without its calibration is an
            # unthresholdable logit — so the fit is checkpoint state, not run-local telemetry.
            # None on a cold start (never enough verified outcomes to fit).
            save_resume(path, {"model_state_dict": model.state_dict(), "scorer_state_dict": scorer.state_dict(),
                        **({"scorer_ema_state_dict": scorer_ema.state_dict()} if scorer_ema is not None else {}),
                        **({"retrieval_state_dict": rheads.state_dict()} if rheads is not None else {}),
                        "trigger_calibration": save_calibration(rstate),
                        "args": vars(args)})
            print(f"saved checkpoint to {path}")
        if isinstance(run, CheckpointedRun):
            checkpoint(epoch, training_complete=True, finished=True)
    if not isinstance(run, CheckpointedRun):
        mark_done(rpath, epoch)


if __name__ == "__main__":
    main()
