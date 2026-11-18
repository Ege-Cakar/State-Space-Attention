from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Range = int | tuple[int, int]
Task = Literal["copy", "add", "sum_mod", "assoc_recall", "cued_copy", "alias_chain", "lm_text", "lm_vt", "s_niah", "khop", "ruler_vt", "mqar", "ngram_lookup"]  # copy = conjoin needles; add = their integer sum
Haystack = Literal["filler", "noise_same_vocab", "noise_separate_vocab", "noise_text"]
# noise_text = hard noise, per task: copy-family fills with random letters; cued splits the letter
# alphabet (haystack bottom half, letter needles top half) so needles stay identifiable; assoc gaps
# sample letters+digits with no accidental letter,letter,digit,digit (fake key-value) window.


@dataclass(frozen=True)
class DataConfig:
    task: Task = "copy"
    haystack: Haystack = "filler"
    train_examples: int = 10_000
    val_examples: int | None = None  # explicit holdout size; None preserves ratio-based splits
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    context_length: Range = 128
    num_needles: Range = 1        # cued_copy: needles PER TYPE (digit + letter); answer = the cued type only
    needle_length: Range = 4
    max_seq_len: int = 1024
    payload_vocab_size: int = 10
    # assoc_recall task (all ignored by copy/sum_mod):
    num_pairs: Range = 16              # B: total key->value pairs in the context
    num_triggered: Range = 4           # K: query-eligible (trigger-marked) pairs; keep K <= model M
    key_length: int = 2                # chars per key (from the noise alphabet)
    value_length: int = 2              # chars per value (from the payload digits)
    pair_gap: Range = (0, 8)           # independently sampled filler chars between pairs (mean 4)
    query_predictability: float = 1.0  # P(query drawn from the triggered set) vs uniform over all pairs
    trigger_token: str = "a"           # eligibility = key starts with this letter (latent trigger; no marker glyph)
    mkvt_tokenization: str = 'legacy'  # Fixed-pool four-arm ablation; legacy keeps the original task.
    query_min_trailing_pairs: int = 2  # queried pair must have >= this many pairs after it (push it beyond the window)
    # alias_chain task (reuses num_pairs = number of CHAINS, num_triggered = eligible chains,
    # key_length = variable-name length, value_length, pair_gap = filler between statements,
    # query_min_trailing_pairs = statements after the queried chain's last link):
    chain_length: Range = 3            # links per chain: 1 root (name+value) + chain_length-1 rebinds (name+name)
    hop_gap: Range = (2, 6)            # min statements between a chain's consecutive links (pushes hops beyond the window)
    alias_query: str = "value"         # "value": RULER-VT-faithful — query the root VALUE, answer = every chain
                                       # name in binding order (root values kept distinct across chains).
                                       # "name": query the final name, answer = the root value.
    alias_marker: str = "abc"          # noise-mode statement marker: exactly three in-noise letters whose
                                       # ordered sequence prefixes every statement. The letters remain ordinary
                                       # noise tokens; only the complete sequence is excluded from gaps.
                                       # Filler mode ignores it because x-delimited islands self-delimit.
    # lm_text task: char-level language modeling over a plain-text corpus (one document per
    # <|endoftext|>-separated block; TinyStories format). context_length = per-example
    # truncation (and the curriculum axis); loss covers every position (answer = all-but-first).
    text_path: str = ""
    lm_split_docs: bool = False   # lm_text draws the DOC-DISJOINT split (train/val/test) instead of
                                  # the full corpus — set by the lm_vt two-phase curriculum's language
                                  # stages so the warmup never sees a held-out VT haystack; standalone
                                  # lm_text leaves it False (full corpus, banked-baseline-preserving).
    lm_name_randomize: float = 0.0  # lm_text: probability that a document's repeated names are replaced by
                                  # fresh random strings (copy-from-context pressure); lm_vt task stages
                                  # never apply it. 0 = off (identical examples to before the option).
    lm_min_doc_chars: int = 0     # lm_vt: drop docs shorter than this (0 = off). The extrapolation eval
                                  # sets it = context so every test example is truly full-length (no
                                  # short-doc contamination of the 5k/10k measurements).
    # s_niah task: RULER's single needle-in-a-haystack at a CONTROLLED depth. The needle start is
    # this fraction of the placeable span (context - key_length - value_length), so 0 = context
    # start and 1 = flush against the query; a (lo, hi) tuple draws the depth uniformly per example.
    s_niah_depth: float | tuple[float, float] = (0.0, 1.0)
    # khop task: the k-hop induction-head benchmark (Sanford, Hsu & Telgarsky, arXiv:2402.09268).
    # context_length = N (their seq_len - 2); payload_vocab_size = |Sigma|; khop_k = the hop count,
    # fixed or drawn uniformly per example from a (lo, hi) Range (their [min_hops, max_hops]).
    khop_k: Range = 4
    # ruler_vt task: RULER Variable Tracking (arXiv:2404.06654 3.2) spliced into a --text-path
    # corpus. chain_length = RULER's num_hops (bindings AFTER the root, so hops + 1 names are
    # returned), key_length = name chars, value_length = value digits. vt_chains = TOTAL chains:
    # 1 is the official config, and vt_chains - 1 distractor chains is RULER's own noise knob.
    vt_chains: int = 1
    # Explicit protocols preserve historical runs. New MQAR recipes select zoology:
    # atomic symbols, unique keys/values, every key queried once, withheld answer inputs.
    # character is the older adaptation; alpha skews key choice, NOT query distance.
    mqar_protocol: str = "character"
    mqar_vocab_size: int = 8192
    mqar_power: float = .01
    mqar_random_filler: bool = False
    mqar_pairs: Range = 16
    mqar_queries: Range = 8
    mqar_alpha: float = 1.0
    # ngram_lookup task (Jelassi et al., arXiv:2402.01032): uniform-random content over the noise
    # alphabet, one unique ngram_n-gram cue, answer = the ngram_k chars after it. ngram_mode
    # "suffix" gives the cue AFTER the content (nothing is salient at write time — the
    # coverage-interpolation probe), "prefix" gives it BEFORE (recurrents filter on the fly).
    ngram_n: int = 5
    ngram_k: int = 8
    ngram_mode: str = "suffix"
    seed: int = 0


def split_sizes(train_examples: int, ratios: tuple[float, float, float],
                val_examples: int | None = None) -> dict[str, int]:
    train_r, val_r, test_r = ratios
    if train_examples < 0 or train_r <= 0 or val_r < 0 or test_r < 0:
        raise ValueError("train_examples must be non-negative and split ratios must be non-negative with positive train ratio")
    if val_examples is not None and val_examples < 0:
        raise ValueError("val_examples must be non-negative")
    return {
        "train": train_examples,
        "val": round(train_examples * val_r / train_r) if val_examples is None else val_examples,
        "test": round(train_examples * test_r / train_r),
    }


def parse_range(text: str) -> Range:
    if ":" not in text:
        return int(text)
    lo, hi = (int(x) for x in text.split(":", 1))
    if lo > hi:
        raise ValueError(f"invalid range {text!r}: lower bound is greater than upper bound")
    return lo, hi


def parse_frange(text: str) -> float | tuple[float, float]:
    if ":" not in text:
        return float(text)
    lo, hi = (float(x) for x in text.split(":", 1))
    if lo > hi:
        raise ValueError(f"invalid range {text!r}: lower bound is greater than upper bound")
    return lo, hi


def range_max(value: Range) -> int:
    return value if isinstance(value, int) else value[1]


def max_example_len(cfg: DataConfig) -> int:
    if cfg.task in ("lm_text", "lm_vt", "ruler_vt"):
        return range_max(cfg.context_length)                  # generators budget query/answer inside
    if cfg.task == "khop":                                    # answer = the k-hop image of the WHOLE
        return 2 * range_max(cfg.context_length) \
            + len(str(range_max(cfg.khop_k))) + len("^?=$")   # context, plus the hop count in decimal
    if cfg.task == "s_niah":                                  # the needle replaces haystack chars in place,
        return range_max(cfg.context_length) + cfg.key_length + cfg.value_length + len("^?=$")  # so only the query/answer add
    if cfg.task == "mqar":                                    # pairs + queries + filler live INSIDE
        return range_max(cfg.context_length) + (2 if cfg.mqar_protocol == "character" else 0)
    if cfg.task == "ngram_lookup":
        return range_max(cfg.context_length) + cfg.ngram_n + cfg.ngram_k + len("^?=$")
    if cfg.task == "assoc_recall":
        pair_w = cfg.key_length + cfg.value_length
        b, g = range_max(cfg.num_pairs), range_max(cfg.pair_gap)
        context_max = b * pair_w + (b + 1) * g
        return context_max + cfg.key_length + cfg.value_length + len("^?=$")  # + query(key) + answer(value) + markers
    if cfg.task == "alias_chain":
        mk = len(cfg.alias_marker) if cfg.haystack == "noise_text" else 0
        stmt_w = mk + max(cfg.key_length + cfg.value_length, 2 * cfg.key_length)
        n = range_max(cfg.num_pairs) * range_max(cfg.chain_length)
        context_max = n * stmt_w + (n + 1) * max(range_max(cfg.pair_gap), 1)   # gaps clamp to >= 1
        if cfg.alias_query == "value":                        # query = root value; answer = all chain names
            qa = cfg.value_length + range_max(cfg.chain_length) * cfg.key_length
        else:                                                 # query = final name; answer = root value
            qa = cfg.key_length + cfg.value_length
        return context_max + qa + len("^?=$")
    if cfg.task == "sum_mod":
        answer_len = 1
    elif cfg.task == "add":                                   # sum of N k-digit numbers < N * 10^k
        answer_len = range_max(cfg.needle_length) + len(str(range_max(cfg.num_needles)))
    else:
        answer_len = range_max(cfg.num_needles) * range_max(cfg.needle_length)
    cue = 2 if cfg.task == "cued_copy" else 0                 # cue after BOS + cue restated in the query
    return range_max(cfg.context_length) + answer_len + len("^?=$") + cue


def add_data_extra_args(p) -> None:
    """assoc_recall / alias_chain data flags, shared across train.py and the experiment scripts."""
    p.add_argument("--val-examples", type=int, default=None)
    from .mkvt_tokens import MODES
    p.add_argument('--mkvt-tokenization', choices=MODES, default='legacy')
    p.add_argument("--num-pairs", default="16"); p.add_argument("--num-triggered", default="4")
    p.add_argument("--key-length", type=int, default=2); p.add_argument("--value-length", type=int, default=2)
    p.add_argument("--pair-gap", default="0:8"); p.add_argument("--query-predictability", type=float, default=1.0)
    p.add_argument("--mqar-pairs", default="16"); p.add_argument("--mqar-queries", default="8")
    p.add_argument("--mqar-alpha", type=float, default=1.0)
    p.add_argument("--mqar-protocol", choices=("character", "zoology"), default="character")
    p.add_argument("--mqar-vocab-size", type=int, default=8192)
    p.add_argument("--mqar-power", type=float, default=.01)
    p.add_argument("--mqar-random-filler", action="store_true")
    p.add_argument("--ngram-n", type=int, default=5); p.add_argument("--ngram-k", type=int, default=8)
    p.add_argument("--ngram-mode", choices=["suffix", "prefix"], default="suffix")
    p.add_argument("--trigger-token", default="a")
    p.add_argument("--query-min-trailing-pairs", type=int, default=2)
    p.add_argument("--chain-length", default="3"); p.add_argument("--hop-gap", default="2:6")
    p.add_argument("--alias-query", choices=["value", "name"], default="value")
    p.add_argument("--alias-marker", default="abc")
    p.add_argument("--text-path", default="")                 # lm_text corpus (TinyStories-format txt)
    p.add_argument("--lm-split-docs", action="store_true")    # lm_text: draw the doc-DISJOINT train/val/test split
    p.add_argument("--lm-min-doc-chars", type=int, default=0) # lm_text/lm_vt: drop docs shorter than this (0 = off)
    p.add_argument("--lm-name-randomize", type=float, default=0.0)  # lm_text stages: randomize repeated names (0 = off)
    p.add_argument("--s-niah-depth", default="0:1")           # s_niah: needle depth, "0.25" fixed or "lo:hi" uniform
    p.add_argument("--khop-k", default="4")                    # khop: hops, "4" fixed or "lo:hi" uniform per example
    p.add_argument("--vt-chains", type=int, default=1)         # ruler_vt: total chains (1 = official; >1 = distractors)


def assoc_recall_kwargs(args) -> dict:
    """Build the assoc_recall / alias_chain DataConfig kwargs from a parsed args namespace."""
    return dict(
        val_examples=getattr(args, "val_examples", None),
        num_pairs=parse_range(args.num_pairs), num_triggered=parse_range(args.num_triggered),
        key_length=args.key_length, value_length=args.value_length, pair_gap=parse_range(args.pair_gap),
        query_predictability=args.query_predictability, trigger_token=args.trigger_token,
        query_min_trailing_pairs=args.query_min_trailing_pairs,
        chain_length=parse_range(args.chain_length), hop_gap=parse_range(args.hop_gap),
        alias_query=args.alias_query, alias_marker=args.alias_marker, text_path=args.text_path,
        lm_split_docs=args.lm_split_docs, lm_min_doc_chars=args.lm_min_doc_chars,
        lm_name_randomize=getattr(args, "lm_name_randomize", 0.0),
        mkvt_tokenization=getattr(args, 'mkvt_tokenization', 'legacy'),
        # getattr: the eval scripts replay checkpoint namespaces that predate these flags
        s_niah_depth=parse_frange(getattr(args, "s_niah_depth", "0:1")),
        khop_k=parse_range(getattr(args, "khop_k", "4")),
        vt_chains=getattr(args, "vt_chains", 1),
        mqar_pairs=parse_range(getattr(args, "mqar_pairs", "16")),
        mqar_queries=parse_range(getattr(args, "mqar_queries", "8")),
        mqar_alpha=getattr(args, "mqar_alpha", 1.0),
        mqar_protocol=getattr(args, "mqar_protocol", "character"),
        mqar_vocab_size=getattr(args, "mqar_vocab_size", 8192),
        mqar_power=getattr(args, "mqar_power", .01),
        mqar_random_filler=getattr(args, "mqar_random_filler", False),
        ngram_n=getattr(args, "ngram_n", 5), ngram_k=getattr(args, "ngram_k", 8),
        ngram_mode=getattr(args, "ngram_mode", "suffix"),
    )
