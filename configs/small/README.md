# Small-scale run configs (3M, 20M, MKVT)

Every small-scale value in `results/paper_results.csv` comes from one run defined here. Each `.jsonl`
file holds one run per line; a run's `id` is `<file>/<run name>`, where the run name is the one in the CSV.

| File | Runs | Tables |
|---|---|---|
| `suite_3m.jsonl` | 816 | 5, 6, 8, 9, 10, 11 |
| `suite_3m_lalte_patched.jsonl` | 17 (laLTE with the short-sequence training patch) | 5, 9 |
| `20m.jsonl` | 20 | 1 |
| `20m_khop_fresh_data.jsonl` | 20 | 1, 7 |
| `20m_mkvt_pretrain.jsonl`, `20m_mkvt_pretrain_std.jsonl` | 48, 48 | 21, 23 |
| `20m_mkvt_auxiliary.jsonl` | 12 | 21 |
| `20m_ssa_pretrain.jsonl` | 48 | 24 |
| `cued_rescore.jsonl` | 9 evaluations at 3,072 tokens | 5, 8 |

## Fields

- `entry`: the program. `experiments/token_train.py` runs as a script, every other entry as a module (`python -m`).
- `args`: the program's arguments, in order. When a flag appears twice, the last one counts.
- `spec` (`experiments.slm.thesis_train` only): the run spec. Its `benchmark_args` is an ordered argument list like `args`.
- Output and W&B arguments are not part of a config; the runner adds them. `{data_dir}`, `{hola_root}` and
  `{lalte_root}` stand for paths the runner fills in.
- `backend`: the model source the run needs on `PYTHONPATH`.
  - `hola`: the HOLA checkout at commit `7135e22` (GDN, HOLA and hybrid rows); pass it with `--hola-root`.
  - `lalte-patched`: `third_party/lalte`.
  - `lalte-upstream`: upstream laLTE (commit `b786cbc`). The runner builds it under the output directory by
    reversing the one-line patch in `third_party/lalte/PATCH.md`, and checks that the result is the upstream source.
- `recorded_runtime`: Python and package versions of the environment the run used, with the record they come
  from. Present only where they were recorded. The runner does not check them; laLTE checks torch and
  transformers itself.
- `recorded_digest`: sha256 of the run definition (`entry`, `args` or `spec`, `backend`, and for re-scores
  `reader`, `seed`, `device`, `context_length`, `examples`). `tests/test_config_small.py` recomputes it.
- Re-scores (`cued_rescore.jsonl`): `reader` is the training run to evaluate with
  `experiments/slm/thesis_cued_eval.py`, `seed` the evaluation seed, and `context_length` and `examples` the values
  the evaluation must report.

## Running

```bash
python experiments/config_small.py list
python experiments/config_small.py show suite_3m/cued3072__ssa_basic_fp32_m14__lr3e-4__s0
python experiments/config_small.py run suite_3m/cued3072__ssa_basic_fp32_m14__lr3e-4__s0 \
    --data-dir data --output-dir out [--wandb-mode online --wandb-project P --wandb-entity E] \
    [--hola-root path/to/HOLA] [--device cuda] [--dry-run]
```

- `--data-dir` holds `tinystories/TinyStories-train.txt` and `wikitext-103/wt103.txt` (sources and sha256
  in `REPRODUCE.md`).
- A run writes to `<output-dir>/<id>/`: the final checkpoint `<run name>.pt`, the per-epoch checkpoint
  `<run name>.resume.pt`, `<run name>.done` when finished, the W&B files, and `spec.json` for spec runs.
- W&B runs offline unless you pass `--wandb-mode online`. Both modes keep the metric journal in the checkpoint,
  which re-scoring reads.
- A killed run resumes from its last epoch when you run it again with the same `--output-dir`. SIGUSR1 or
  SIGTERM to the runner makes the trainer checkpoint at the end of the epoch and exit with code 75; Ctrl-C
  stops it at once. The trainer runs in its own process group and hears of a stop only from the runner, since
  the helper processes torch.compile starts die of SIGUSR1. Under Slurm, signal only the batch shell
  (`experiments/run_config.sbatch` shows how). Running a finished run again starts it from scratch.
- A re-score evaluates its reader's checkpoint in the same `--output-dir`, so train the reader first.
- `--dry-run` prints the steps (command, environment, working directory, files to write) without running them.

## Running many configs

```bash
python experiments/config_small.py pack suite_3m/cued3072__ --budget-gb 70 --devices 0,1 \
    --data-dir data --output-dir out [--wandb-mode ...] [--hola-root path/to/HOLA] [--dry-run]
```

- The first argument is an id prefix, or a file with one config id per line.
- `gpu_gb` on each line is the run's estimated GPU memory in GB. It is not part of the run definition.
  Runs start largest first. Each device starts the first queued run whose estimate fits in what is left of
  `--budget-gb`, and starts more as runs exit. A device with nothing running takes the next run even if its
  estimate exceeds the budget. `--devices` defaults to `CUDA_VISIBLE_DEVICES`, else `0`.
- Finished configs are skipped: a training run with `<run name>.done`, a re-score with its `<run name>.json`
  report. Unfinished runs resume from their last epoch. A re-score starts after its reader finishes. It is
  skipped when its reader is neither selected nor finished.
- Each run logs to `<output-dir>/<id>/<run name>.log`, appending across restarts.
- SIGUSR1 or SIGTERM to `pack` is forwarded to every running trainer. Each trainer saves a checkpoint at the
  end of its epoch and exits; Ctrl-C stops them at once. `pack` starts no new runs and exits with code 75 once the running ones have
  stopped. Running the same command again continues.
- Exit code: 0 when every selected config has finished, 1 when any run failed or was skipped, 75 when stopped.
