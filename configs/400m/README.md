# 400M configs

Every 400M run behind the paper's tables: the data it reads, the 8 pretraining runs, the 70
post-training stages, the evaluations and the diagnostics run on trained checkpoints, and the scorer transfers (the
400M scorer on a frozen Transformer, and scorers trained on Qwen3-1.7B-Base moved to Qwen3-1.7B and Gemma 4 E2B).
One JSON file per config; its id is its path here without `.json` (e.g. `posttrain/khop/ssa-frozen/extra880`).

| Directory | Contents |
|---|---|
| `data/` | Data products. `producer` names the library step that writes `D/<name>/`; `inputs` and `requires` name the products it reads; `content_digests` holds the content digest of each recorded corpus |
| `pretrain/` | Pretraining runs: the complete `config` (data path and W&B are added at run time) |
| `posttrain/` | Post-training stages: `pilot/`, `refine/`, `khop/<model>/{original,fresh,extra880}`, the component ablations `ablation/<arm>`, the DMS and DCP chains `{dms,dcp}/<stage>`, DCP's gamma calibration `dcp-calibration/gamma-<g>`, k-hop inside 8K inputs `haystack/<model>/<arm>` and a new scorer on the frozen Transformer `scorer-retrofit/transformer-2k/m34-w1/{pilot,continue}` |
| `eval/` | Evaluations: `eval/<stage>/<step>.json` scores `indices` of the stage's suite at `step` (`final`, `parent` or an update count). With `kv_eviction` (`eviction/`, `dms/`, `dcp/`) the cells are decoded under that cache-eviction policy and written to `O/<id>/`; with `tests` (`haystack/`) the config names its own test sets and decoder; with `transfer` (`scorer-transfer/`) the stage's scorer reads with the final checkpoint of `transfer.reader`, converted to an SSA reader, and the cells are written to `O/<id>/NNN.json` |
| `hf/` | Scorers on Hugging Face readers. `hf/train/qwen3-1.7b-base/<layout>/stage{1,2}` (kind `hf_train`) train a new scorer on frozen Qwen3-1.7B-Base; `hf/eval/<model>/...` (kind `hf_eval`) score a model, with full attention or with a trained scorer (`scorer`, at `scorer_step`), on the 26 RULER test sets and write `O/<id>/<test set>.json`. `mode` names the evaluator; `python`, when present, the Python command the evaluation runs with |
| `diagnostics/` | One script under `experiments/diagnostics/` run on finished checkpoints: `checkpoints` and `data` map the script's flags to training configs (their final checkpoint) and data products; complete when every file of `outputs` exists in `O/<id>/` |
| `suites/` | Evaluation lists named by the stages (`evaluations`) |
| `inputs/` | Builder inputs: the post-training data recipe, the pilot recipe, the SSA recovery policy, the recorded Qwen3-1.7B-Base reader settings and the Gemma environment's requirements |

A post-training config names its `parent` config and a `builder` with `args` (and, for some pilots,
explicit `overrides`). Its run config is derived from the parent's final checkpoint by the library
function the builder names (see `derive` in `experiments/config_400m.py`); `expect` is that config with
data paths written `@data:...`, sha256 pins written `<sha256>` and W&B written `<wandb>`, and
`recorded_digest` is the digest of the run's recorded config in the same form. The runner refuses a
derived config that differs from `expect`. `resources` holds the recorded GPU count and micro-batch
(and `retain_every`, the checkpoint retention that keeps the `readouts`; `stop_after`, for a run that stops early on
purpose and is complete at that update).

An `hf_train` config has no pretrained parent in `pretrain/`: its first stage is built from the recipe of the pilot
its `args.recipe` names, derived from the stored configs as `chain` derives it (so that pilot need not be trained), and
the reader settings in `inputs/`; its second stage from the first stage's final checkpoint. `build-hf` writes
`O/<id>/config.json` and `plan.json` (the config, corpus and parent identities the trainer checks), and the trainer
writes `O/<id>/run/`. The retrofit onto the Transformer (`posttrain/scorer-retrofit/`) takes its recipe the same way
and pins the hash of the converted reader.

## Chain

```
data/tinystories -> data/posttrain-v1 -> data/refine-allfresh -> data/khop-bpe24960 -> data/khop-atomic
                 -> data/khop-n256 -> data/khop-fresh -> data/khop-extra880
data/slimpajama-15b -> data/language-test -> data/khop-monitor
pretrain/<model> -> posttrain/pilot/<model> -> posttrain/refine/<model> -> posttrain/khop/<model>/original -> fresh -> extra880
```

`data/khop-bpe24960` is not read by any paper run: its single-token form (`khop-atomic/data/joint-s100`)
is one of the corpora the three N=256 k-hop tranches are drawn new against.

`posttrain/khop/ssa-frozen/*` also reads the built configs of `posttrain/khop/ssa-trainable/{original,fresh}`
(the frozen-scorer replay of the same recipe); `run-chain` builds those plans first. `pilot/ssa-equal-recovery` and
the `ssa-scorer4x896` chain end at the pilot and refinement.

```
pretrain/ssa -> posttrain/ablation/<arm>
pretrain/transformer-2k -> posttrain/{dms,dcp}/pilot -> refine -> khop-original -> khop-fresh -> khop-extra880
pretrain/transformer-2k -> posttrain/dcp-calibration/gamma-<g> -> diagnostics/dcp-calibration/decision
data/slimpajama-15b, data/language-test -> data/khop-haystack-filler -> data/khop-haystack
                                        -> data/khop-haystack-fresh-filler -> data/khop-haystack-fresh
posttrain/refine/<model> -> posttrain/haystack/<model>/from-mixed -> from-mixed-continued
posttrain/khop/<model>/extra880 -> posttrain/haystack/<model>/from-khop
posttrain/khop/transformer-2k/extra880 -> posttrain/scorer-retrofit/transformer-2k/m34-w1/pilot -> continue
posttrain/refine/ssa, posttrain/khop/transformer-2k/extra880 -> eval/scorer-transfer/transformer-2k/<embeddings>
data/posttrain-v1 -> data/qwen-ruler-pilot, data/qwen-ruler-test;  data/refine-allfresh -> data/qwen-ruler-refine
data/qwen-ruler-pilot -> hf/train/qwen3-1.7b-base/<layout>/stage1 -> stage2 (data/qwen-ruler-refine)
  -> hf/eval/<model>/<layout>/7800 (data/qwen-ruler-test)
```

An ablation arm is `pilot/ssa-equal-recovery` with one declared change (`args.ablation`). A DMS or DCP stage is the
`transformer-2k` stage named by `args.reference` with eviction gates added to the model, so it reads that stage's
built config, as the frozen replay does. A `haystack` stage pins `posttrain/khop/<model>/original` as its
reference recipe in the same way.

## Running

```bash
python experiments/config_400m.py list
python experiments/config_400m.py show posttrain/refine/ssa
python experiments/config_400m.py run data/posttrain-v1 --data-dir D --output-dir O --ruler-root RULER --tokenizer TOK
python experiments/config_400m.py run pretrain/ssa --data-dir D --output-dir O
python experiments/config_400m.py run posttrain/pilot/ssa --data-dir D --output-dir O
python experiments/config_400m.py run eval/pilot/ssa/1560 --data-dir D --output-dir O --tokenizer TOK
```

`--dry-run` prints the commands without running them. Rerunning a training command resumes it; rerunning
an evaluation writes only its missing results.
To stop `run` or `run-chain`, send SIGUSR1 or SIGTERM (or Ctrl-C) to the runner: the running step stops (a
trainer checkpoints at the end of its update), no further step starts and the runner exits 75; rerun the same
command to resume. Under Slurm, the pretraining launcher still requeues the job with `scontrol` when its run
stops early, as before.

Every data product ends with a check of its corpora against `content_digests`: the digest of
`needle_task/slm/corpus_digest.py` covers a corpus's tokens, offsets, labels and records, not its location
or provenance. A missing, unreadable or differing corpus stops the run and is listed;
`--accept-data-mismatch` reports a corpus whose content differs and continues, but a missing or unreadable
corpus always stops it. `python experiments/config_400m.py verify-data data/NAME --data-dir D` runs the
same check on data that already exists. Sources fetched live, such as the RULER essays, can change and
then change every corpus built from them.

- `--tokenizer`: a local snapshot directory of `mistralai/Mistral-7B-v0.1` at revision
  `27d67f1b5f57dc0953326b2601d68371d40ea8da` (the directory named by the revision). `data/khop-bpe24960`
  and RULER evaluations load the same revision by name from the Hugging Face cache (`HF_HOME`).
- `--ruler-root`: a clean checkout of NVIDIA RULER at the commit in `inputs/posttrain_v1_recipe.json`,
  with its data-generation dependencies installed.
- `--hola-root`: a checkout of `scale-lab-ai/HOLA` at commit `7135e22` (GDN and HOLA models).
- `data/tinystories`: place `TinyStories-train.txt` in `D/tinystories/`; the runner checks its sha256.
- W&B defaults to offline (`--wandb-mode online|offline|disabled`, `--wandb-project`, `--wandb-entity`).
  Pretraining and pilot runs take these settings; later stages keep their parent's W&B destination,
  because the stage contracts compare a stage's config with its parent's.
- `--gpus` and `--micro-batch` override the recorded world size and per-GPU micro-batch (the global
  batch is unchanged) and print a warning: reduction order and per-rank random streams change, so
  results may differ. Stages whose contract inherits the parent's micro-batch reject a different one.

## Running a chain

```bash
python experiments/config_400m.py run-chain eval/khop/ssa-frozen/extra880/880 --data-dir D --output-dir O \
    --ruler-root RULER --tokenizer TOK --dry-run
python experiments/config_400m.py run-chain all --data-dir D --output-dir O --ruler-root RULER --tokenizer TOK
```

`run-chain TARGET` runs every config TARGET (a config id, or `all` for every config) depends on that is
not complete, in dependency order, then TARGET. The graph is read from the configs: a stage's `parent`,
the data products a config names (`requires` and every `@data:` reference, in the config and in its
suite) and an evaluation's stage. Two edges need only a built plan, so only that config's build step runs:
`args.reference` (the frozen replay reads the reference stage's derived config) and an evaluation at
`step: parent` (it reads the stage's manifest and the parent's checkpoint). A cycle or an unknown id stops
it. It first prints every config in order with its status; `--dry-run` prints that and every command.

Complete means:

- data: every corpus equals its `content_digests` entry, as `verify-data` checks (a corpus that differs
  counts only with `--accept-data-mismatch`, and without it the chain stops before running anything; a
  missing or unreadable corpus never counts);
  `data/tinystories`: the file has its recorded size and sha256;
- pretraining and post-training: the final checkpoint has finished (`step == total_steps`; pretraining
  also `total_tokens`);
- evaluation: every result exists and records the checkpoint and step its plan names, and its per-hop
  sidecar scores that result. A result that records another checkpoint stops the chain. A transfer result must
  record the two checkpoints and the embeddings its config names; an `hf_eval` result with a scorer must record
  that scorer's final checkpoint and `scorer_step`;
- `hf_train`: the final checkpoint `O/<id>/run/latest.pt` has finished.

An incomplete config runs through `run`, so rerunning the chain resumes training and writes only the
missing results. Corpus writers refuse a non-empty output: move a partial data product aside. Every config
is planned before any runs, so a missing `--tokenizer` or `--ruler-root` fails first. The run options
apply to every config; each training config uses its recorded GPU count unless `--gpus` is given. The
status check rehashes every corpus of the chain (`data/slimpajama-15b` alone is tens of GB).

## Reproducibility notes

- `posttrain/pilot/ssa` (`note`): the recorded run moved from 4 to 8 GPUs after update 200; that
  continuation is not bitwise reproducible.
- `pretrain/ssa-recovery-on` (`note`): its recovery snapshot sets `attention_control`, `kv_dtype` and
  `stage_gate_source` to the trainer defaults, which is how that run behaved. Recovery snapshots hold the
  trainer defaults for its logging and path arguments, which training does not read.
- `data/posttrain-v1` fetches public assets, including essays from their URLs; changed pages change the
  RULER examples and everything downstream, and the data check reports which corpora differ.
- Recorded evaluations decoded with `full_prefix_recompute`; `posttrain evaluate` uses it for every suite here.
  The 400M transfer cells and the Qwen scorer evaluations generate with checked drafts: a token drafted from a
  key-value cache is kept only where one full forward of the prefix gives the same token. Gemma 4 E2B decodes with
  its own cached loop, and the full-attention Qwen models with transformers' greedy generation.
- `posttrain/scorer-retrofit/transformer-2k/m34-w1/continue` and `hf/train/qwen3-1.7b-base/*/stage2` (`note`): the
  recorded runs stopped at their 1,560-update readout and resumed; these configs train straight through.
- The `hf/eval/gemma-4-e2b/*` configs run in their own environment (`inputs/gemma-requirements.txt`, transformers
  5.24.1), named by their `python` field; uv builds it on first use.
