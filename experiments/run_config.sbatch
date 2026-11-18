#!/bin/bash
# Run one config, or one line of a file of config ids as an array task, under Slurm. Add your cluster's
# partition, account, GPUs and time limit on the command line, e.g.
#   sbatch --partition=gpu --gres=gpu:1 --time=48:00:00 experiments/run_config.sbatch \
#       small/suite_3m/alias3ccur__gdn3_full_4h_ff903__lr1e-4__s0 --data-dir data --output-dir outputs
#   python experiments/run_config.py list | grep '^small/suite_3m/' > ids.txt
#   sbatch --array=0-815 --gres=gpu:1 experiments/run_config.sbatch ids.txt --data-dir data --output-dir outputs
# 400M configs record their GPU count (override with --gpus); see configs/400m/README.md.
# Add --signal=B:USR1@1800 to stop a run 30 minutes before the time limit: it checkpoints and exits 75, and
# submitting it again resumes it. Configs whose entry is experiments.slm.thesis_train ran in the second environment
# (REPRODUCE.md): submit them with PYTHON=venv-lalte/bin/python in the environment.
#SBATCH --job-name=ssa-config
#SBATCH --cpus-per-task=8
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
id=$1; shift
if [ -f "$id" ]; then id=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$id"); fi
if [ -n "${PYTHON:-}" ]; then exec "$PYTHON" experiments/run_config.py run "$id" "$@"; fi
exec uv run --no-sync python experiments/run_config.py run "$id" "$@"
