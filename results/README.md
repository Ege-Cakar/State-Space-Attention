# Paper results

`paper_results.csv` holds every per-run value behind the paper's Tables 1-37, one row per run (or
evaluation, or timed cell) and printed cell, so each printed number can be recomputed from it.

| Column | Meaning |
|---|---|
| `table` | Table number |
| `row`, `column` | The table's row and column labels as printed (two-level headers joined with ` / `). A cell that prints several numbers (`a / b / c`, or `a (b)`) gets one column per number, named after the header with the part appended (`Run A / 2K`, `h=4 / exact`, `Soft phase / ratio`); rows whose label takes two table columns join them with ` \| ` |
| `metric` | What `value` measures, with units. `derived:` marks a value computed from other rows of the same cell (a mean over tasks, a change after minus before, a ratio) |
| `config` | The config that produces the value: its id in `configs/` (`python experiments/run_config.py show <config>`). A change between two evaluations is written `<after> minus <before>` |
| `eval_index` | Which result of the config the value is: for 400M evaluations, the position of the evaluation in the suite the eval config scores (or the test set's name); for diagnostics, the key in the script's output; for `cost/` configs, the cell id (one JSON per cell, also a row of `summary.csv`) |
| `lr`, `seed` | Peak (reader) learning rate and seed |
| `value` | The run's value in the printed units, unrounded; empty for runs that did not finish |
| `used` | 1 if the value enters the printed number (both learning rates when they give the same mean); 0 for the learning rate not selected, unfinished runs, and values used only to select the learning rate |
| `reported` | The number printed in the cell |
| `note` | Values that are not the run's own final output, and rows without a run |

A printed number is the value of the cell's last used `derived:` row if it has one, the minimum of its used rows
where the metric says so (Table 37), and otherwise the mean of its used rows. Ranges printed next to a mean are the
smallest and largest used value of the same rows. `tests/test_paper_results.py` checks this for every cell.

Table 21 has two runs per arm with the same config and seed; the column (`Run A`, `Run B`) and the `note` say
which run a row is. Tables 11, 12 and 35 report analytical or configured quantities, Table 28 times read from the
training logs of the recorded runs, and a few cells of Tables 21 to 23 configured sizes or counts; their rows have
an empty `config` and say so in `note`. Rows copied from another table's evaluation (for example the SSA row of Table 22)
say so in `note`.
