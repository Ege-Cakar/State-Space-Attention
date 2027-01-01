# State Space Attention (SSA)

SSA is a decoder language model without full attention. Each layer attends to a fixed local window
plus a fixed-capacity memory of past chunks, and a learned scorer decides which chunks stay in memory.

This repository holds the model code, the trainers and evaluators, and a config for every run behind the
paper's tables: the 3M- and 20M-parameter synthetic-task suites, the MKVT studies, the 400M-parameter
language models (pretraining, post-training, evaluation, ablations, cache-eviction baselines and diagnostics),
the scorer transfers to other readers (a 400M Transformer, Qwen3 and Gemma 4) and the training and inference cost
measurements.

## Install

```bash
uv sync --group test
uv run pytest tests
```

## Running an experiment

```bash
uv run python experiments/run_config.py list
uv run python experiments/run_config.py show small/suite_3m/cued3072__ssa_basic_fp32_m14__lr3e-4__s0
uv run python experiments/run_config.py run small/suite_3m/cued3072__ssa_basic_fp32_m14__lr3e-4__s0 \
    --data-dir data --output-dir out
```

A config's id is its path under `configs/`. [REPRODUCE.md](REPRODUCE.md) covers the environment, data,
the 400M chain and Slurm; `results/paper_results.csv` names the config behind every value in the
paper's tables ([results/README.md](results/README.md)).

## Layout

| Path | Contents |
|---|---|
| `needle_task/` | Models (SSA, Transformer, GDN and HOLA adapters, the DMS Transformer), synthetic tasks and the small-scale trainer; `slm/` is the 400M pipeline: data preparation, pretraining, post-training, evaluation, the cache-eviction decoders, the fast inference decoder, and the scorer retrofit and transfer onto other readers (Qwen3 and Gemma 4 through Hugging Face) |
| `experiments/` | `run_config.py` (runs any config) and its Slurm wrapper, the config backends `config_small.py` and `config_400m.py`, the token trainer, the 3M baseline trainer and evaluators (`slm/`), the cost measurements and the diagnostics run on trained 400M checkpoints (`diagnostics/`) and the WikiText preparation script (`data_prep/`) |
| `experiments/parallel_train.py`, `needle_task/ssa_parallel.py` | The retired parallel (Jacobi mask iteration) version of SSA described in the paper |
| `configs/` | One config per run: `small/` (3M, 20M, MKVT), `400m/` (data, pretraining, post-training, evaluations, diagnostics, scorer transfer), `cost/` (training and inference cost) |
| `results/` | Every per-run value behind the paper's tables |
| `tests/` | Test suite |
| `third_party/lalte/` | The laLTE baseline (MIT), with the short-sequence training patch the paper describes |
| `licenses/` | Licenses of third-party code and data generators included here |

## License

MIT ([LICENSE](LICENSE)). Third-party code keeps its own license (`licenses/`, `third_party/lalte/LICENSES/`).
