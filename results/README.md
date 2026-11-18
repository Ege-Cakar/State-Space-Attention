# Paper results

`paper_results.csv` holds every per-run value behind the paper's Tables 1-24, one row per run (or
evaluation) and printed cell, so each printed number can be recomputed from it.

| Column | Meaning |
|---|---|
| `table` | Table number |
| `row`, `column` | The table's row and column labels as printed (two-level headers joined with ` / `) |
| `metric` | What `value` measures, with units. `derived:` marks a value computed from other rows of the same cell (a mean over tasks, a change after minus before) |
| `config` | The config that produces the value: its id in `configs/` (`python experiments/run_config.py show <config>`). A change between two evaluations is written `<after> minus <before>` |
| `eval_index` | For 400M evaluations, the position of the value's evaluation in the suite the eval config scores |
| `lr`, `seed` | Peak learning rate and seed |
| `value` | The run's value in the printed units, unrounded; empty for runs that did not finish |
| `used` | 1 if the value enters the printed number (both learning rates when they give the same mean); 0 for the learning rate not selected, unfinished runs, and values used only to select the learning rate |
| `reported` | The number printed in the cell |
| `note` | Values that are not the run's own final output, and rows without a run |

Tables 12, 13 and 22 report analytical or configured quantities; their rows have an empty `config` and
say so in `note`.
