# Paper results

`paper_results.csv` holds every per-run value behind the paper's tables, one row per run (or
evaluation, or timed cell) and printed cell, so each printed number can be recomputed from it.

| Column | Meaning |
|---|---|
| `table` | The table's label in the paper's LaTeX source, for example `tab:posttraining_final` (the final 400M post-training results); a label stays the same when tables are renumbered |
| `row`, `column` | The table's row and column labels as printed (two-level headers joined with ` / `). A cell that prints several numbers (`a / b / c`, or `a (b)`) gets one column per number, named after the header with the part appended (`Run A / 2K`, `h=4 / exact`, `Soft phase / ratio`); rows whose label takes two table columns join them with ` \| `. A reference to another table is written with its label |
| `metric` | What `value` measures, with units. `derived:` marks a value computed from other rows of the same cell (a mean over tasks, a change after minus before, a ratio) |
| `config` | The config that produces the value: its id in `configs/` (`python experiments/run_config.py show <config>`). A change between two evaluations is written `<after> minus <before>` |
| `eval_index` | Which result of the config the value is: for 400M evaluations, the position of the evaluation in the suite the eval config scores (or the test set's name); for diagnostics, the key in the script's output; for `cost/` configs, the cell id (one JSON per cell, also a row of `summary.csv`) |
| `lr`, `seed` | Peak (reader) learning rate and seed. For a scorer trained on a frozen reader, or moved to another reader with no training, the scorer's; empty for a Hugging Face model used as released, with no training run |
| `value` | The run's value in the printed units, unrounded; empty for runs that did not finish |
| `used` | 1 if the value enters the printed number (both learning rates when they give the same mean); 0 for the learning rate not selected, unfinished runs, and values used only to select the learning rate |
| `reported` | The number printed in the cell |
| `note` | Values that are not the run's own final output, and rows without a run |

A printed number is the value of the cell's last used `derived:` row if it has one, the minimum of its used rows
where the metric says so (`tab:mkvt_ssa`, SSA on MKVT at the end of training), and otherwise the mean of its used rows.
Ranges printed next to a mean are the smallest and largest used value of the same rows. `tests/test_paper_results.py`
checks this for every cell.

The component ablations (`tab:ablations`) have two runs per arm with the same config and seed; the column (`Run A`,
`Run B`) and the `note` say which run a row is. The 400M state and training budgets (`tab:400m_state`,
`tab:400m_training_budget`) and the MKVT budgets (`tab:mkvt_schedule`) report analytical or configured quantities, the
400M update times (`tab:cost_runs`) times read from the training logs of the recorded runs, and a few cells of
`tab:ablations`, `tab:eviction` and `tab:dms` configured sizes or counts; their rows have an empty `config` and say so
in `note`. Rows copied from another table's evaluation (for example the SSA row of `tab:eviction`) say so in `note`.

Scorer transfer: the first two rows of `tab:scorer-transfer-400m` copy the evaluations behind
`tab:scorer_capacity_refinement` and `tab:posttraining_final`; its other rows score the same 58 cells of suite
`mixed58` (the k-hop cells are evaluated but not printed). `tab:scorer-transfer-7800` scores the 26 RULER test sets
re-tokenized for Qwen (`data/qwen-ruler-test`), except the full-attention column of Qwen3-1.7B-Base, which reads the
400M test sets with each prompt decoded and re-encoded for Qwen.
