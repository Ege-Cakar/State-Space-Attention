"""Figure "SSA against a full-attention Transformer for our 400M configuration": cost against context length.

    python experiments/diagnostics/cost_figure.py --train ID,... --infer ID,... --output DIR [--shape 400m]

Reads summary.csv of the named cost/ runs (cost_grid.py outputs, siblings of DIR) and writes
DIR/cost_scaling_<shape>.{pdf,png}. Training panels: time per update relative to the Transformer and peak
memory (slice-32 runs); inference panels: decoding time per token and key-value cache of the fast decoders (SSA
reading the prompt in blocks of 32). A cell that ran out of memory is left out of its line. Needs matplotlib only.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

CONTEXTS = (2048, 4096, 8192, 16384, 32768, 65536)
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e1e0d9'
GRAY, BLUE, ORANGE = '#52514e', '#2a78d6', '#eb6834'
STYLE = {'tx': dict(color=GRAY, marker='o', ls='-', lw=1.1, ms=3, zorder=5),   # thin and on top: it coincides with SSA in (b)
         'hard': dict(color=BLUE, marker='s', ls='-', lw=2.2, ms=5),
         'soft': dict(color=ORANGE, marker='^', ls=(0, (4, 2)))}
LABEL = {'tx': 'Transformer', 'hard': 'SSA, hard phase (and SSA at inference)', 'soft': 'SSA, soft phase'}


def rows(out, runs):
    """Cell id -> summary row over the named runs (later runs win)."""
    return {r['id']: r for run in runs.split(',') for r in csv.DictReader((Path(out).parent/run/'summary.csv').open())}


def main(train, infer, out, shape):
    sliced, fast = rows(out, train), rows(out, infer)

    def series(table, pattern, column, scale=lambda value, context: value):
        cells = [table.get(pattern.format(shape=shape, context=c)) for c in CONTEXTS]  # a missing cell was not run
        return [scale(float(r[column]), c) if r and r['status'] == 'ok' else None for r, c in zip(cells, CONTEXTS)]

    seconds = lambda kind: series(sliced, 'train-{shape}-t{context}-' + kind, 'ms_per_1k_tokens', lambda v, c: v * c / 1e6)
    peak = lambda kind: series(sliced, 'train-{shape}-t{context}-' + kind, 'peak_allocated_gib')
    decode = lambda kind, column: series(fast, 'infer-fast-{shape}-t{context}-' + kind, column)
    over = lambda a, b: [x / y if x is not None else None for x, y in zip(a, b)]

    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((name for name in ('Schibsted Grotesk', 'Helvetica Neue', 'Helvetica', 'Arial') if name in installed), 'DejaVu Sans')
    plt.rcParams.update({'font.family': family, 'font.size': 8, 'axes.edgecolor': '#c3c2b7', 'axes.linewidth': .6,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK, 'pdf.fonttype': 42})
    tx_time = seconds('full')
    panels = [
        ('(a) Training time per update (x Transformer)', [('tx', [1.] * len(CONTEXTS)), ('hard', over(seconds('hard'), tx_time)),
                                                          ('soft', over(seconds('soft'), tx_time))]),
        ('(b) Peak training memory (GiB)', [('tx', peak('full')), ('hard', peak('hard')), ('soft', peak('soft'))]),
        ('(c) Decoding time per token (ms)', [('tx', decode('transformer', 'ms_per_generated_token')),
                                              ('hard', decode('ssa-block32', 'ms_per_generated_token'))]),
        ('(d) Key-value cache held (GiB)', [('tx', [v / 1024 for v in decode('transformer', 'kv_state_mib')]),
                                            ('hard', [v / 1024 for v in decode('ssa-block32', 'kv_state_mib')])]),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(5.5, 3.7), sharex=True)
    handles = {}
    for axis, (title, lines) in zip(axes.flat, panels):
        for key, values in lines:
            points = [(i, v) for i, v in enumerate(values) if v is not None]
            handles[key], = axis.plot(*zip(*points), **{'lw': 1.5, 'ms': 4, 'mec': 'white', 'mew': .8, **STYLE[key]}, label=LABEL[key])
        axis.set_title(title, loc='left', fontsize=8, pad=5)
        axis.set_ylim(bottom=0)
        axis.set_xticks(range(len(CONTEXTS)), [f'{c // 1024}K' for c in CONTEXTS])
        axis.grid(axis='y', color=GRID, lw=.6)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
        axis.tick_params(length=0)
    for axis in axes[1]:
        axis.set_xlabel('Context length (tokens)', color=MUTED)
    figure.legend([handles[k] for k in LABEL], list(LABEL.values()), loc='upper center', ncol=3, frameon=False, fontsize=7.5,
                  handlelength=2.6, columnspacing=1.6, bbox_to_anchor=(.5, 1.0))
    figure.tight_layout(rect=(0, 0, 1, .94), h_pad=1.2, w_pad=1.4)
    Path(out).mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'png'):
        figure.savefig(Path(out) / f'cost_scaling_{shape}.{suffix}', dpi=300)
    print('font:', family, '| wrote', Path(out) / f'cost_scaling_{shape}.pdf')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train', required=True, help='comma-separated cost/ training runs (later runs win)')
    parser.add_argument('--infer', required=True, help='comma-separated cost/ inference runs (later runs win)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--shape', default='400m')
    args = parser.parse_args()
    main(args.train, args.infer, args.output, args.shape)
