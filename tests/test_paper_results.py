"""results/paper_results.csv: every config it names exists, every paper table has rows, and every printed number is
recomputed from the rows of its cell."""
import csv
import re
import sys
from collections import defaultdict
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_config import ids  # noqa: E402

ROWS = list(csv.DictReader(open(ROOT/'results/paper_results.csv', newline='')))
NUMBER = re.compile(r'([+−-]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?')


def test_configs_exist():
    known = set(ids())
    named = {c for r in ROWS if r['config'] for c in r['config'].split(' minus ')}
    assert named - known == set()


TABLES = (  # the paper's table labels, in the paper's order
    'scaling', 'posttraining_final', 'scorer-transfer-400m', 'scorer-transfer-7800', 'cued', 'khop_3m', 'khop_lr', 'khop',
    'retention', 'laLTE', 'ssa_variants', 'ssa_hybrids', '400m_state', '400m_training_budget', 'khop_exact',
    'equal_recovery_pilot', 'scorer_capacity_pilot', 'scorer_capacity_refinement', 'scorer_capacity_ruler',
    'posttraining_task_forgetting', 'posttraining_language_forgetting', '400m_khop_progress', 'ablations', 'eviction', 'dms',
    'haystack', 'forced_window', 'distance_cap', 'window_size', 'cost_runs', 'cost_grid', 'cost_train_400m',
    'cost_soft_prompt', 'cost_memory', 'inference_scaling', 'mkvt_pretrain', 'mkvt_schedule', 'onset', 'mkvt_ssa')


def test_every_table_has_rows():
    assert len(TABLES) == 39 and {r['table'] for r in ROWS} == {'tab:'+t for t in TABLES}
    assert [t for t in dict.fromkeys(r['table'] for r in ROWS)] == ['tab:'+t for t in TABLES]   # rows in the paper's order


def printed(reported):
    """The number a cell prints, or None for text ('oom', 'not run', '1 of 3*', '576 (shared)', '10^-4')."""
    m = NUMBER.fullmatch(re.sub(r'(†|\*| s|×)$', '', reported.strip()))
    return m and Decimal(('-' if m[1] in ('−', '-') else '') + m[2].replace(',', '') + (m[3] or ''))


def test_printed_numbers_follow_from_their_rows():
    """A cell's number is its last used `derived:` row if it has one (a mean over settings, a change or a ratio), the
    minimum of its used rows if the metric says so, and otherwise the mean of its used rows."""
    cells = defaultdict(list)
    for r in ROWS:
        cells[r['table'], r['row'], r['column']].append(r)
    checked = 0
    for key, rows in cells.items():
        assert len({r['reported'] for r in rows}) == 1, key
        target, used = printed(rows[0]['reported']), [r for r in rows if r['used'] == '1' and r['value']]
        if target is None or not used:
            continue
        derived = [r for r in used if r['metric'].startswith('derived:')]
        values = [Decimal(r['value']) for r in used]
        value = (Decimal(derived[-1]['value']) if derived else min(values) if 'cell = minimum' in used[0]['metric']
                 else sum(values) / len(values))
        quantum, eps = Decimal(1).scaleb(target.as_tuple().exponent), abs(value) * Decimal('1e-12')
        # a value on a rounding boundary may print either way: binary floating point puts it a hair to either side
        assert target in {(v).quantize(quantum, mode) for v in (value - eps, value, value + eps)
                          for mode in (ROUND_HALF_EVEN, ROUND_HALF_UP)}, (key, value)
        checked += 1
    assert checked > 1200


def test_rows_without_a_value_say_why():
    for r in ROWS:
        assert r['value'] or r['note'] or r['used'] == '0', r
        assert r['used'] in ('0', '1'), r
