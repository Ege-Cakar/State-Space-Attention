# 400M configs

Every 400M run behind the paper's tables: the data it reads, the 8 pretraining runs, the 46
post-training stages and the evaluations. One JSON file per config; its id is its path here without
`.json` (e.g. `posttrain/khop/ssa-frozen/extra880`).

| Directory | Contents |
|---|---|
| `data/` | Data products. `producer` names the library step that writes `D/<name>/`; `inputs` and `requires` name the products it reads; `content_digests` holds the content digest of each recorded corpus |
| `pretrain/` | Pretraining runs: the complete `config` (data path and W&B are added at run time) |
| `posttrain/` | Post-training stages: `pilot/`, `refine/`, `khop/<model>/{original,fresh,extra880}` |
| `eval/` | Evaluations: `eval/<stage>/<step>.json` scores `indices` of the stage's suite at `step` (`final`, `parent` or an update count) |
| `suites/` | Evaluation lists named by the stages (`evaluations`) |
| `inputs/` | Builder inputs: the post-training data recipe, the pilot recipe and the SSA recovery policy |

A post-training config names its `parent` config and a `builder` with `args` (and, for some pilots,
explicit `overrides`). Its run config is derived from the parent's final checkpoint by the library
function the builder names (see `derive` in `experiments/config_400m.py`); `expect` is that config with
data paths written `@data:...`, sha256 pins written `<sha256>` and W&B written `<wandb>`, and
`recorded_digest` is the digest of the run's recorded config in the same form. The runner refuses a
derived config that differs from `expect`. `resources` holds the recorded GPU count and micro-batch
(and `retain_every`, the checkpoint retention that keeps the `readouts`).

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
  sidecar scores that result. A result that records another checkpoint stops the chain.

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
