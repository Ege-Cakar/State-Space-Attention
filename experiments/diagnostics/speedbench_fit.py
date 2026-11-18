"""Fit and plot the speedbench results: time and memory scaling of SSA vs the transformer.

Reads the JSON files speedbench.py wrote, fits per-architecture power laws

    time_per_ktok ~ a * params^alpha * ctx^beta        (log-log least squares)
    peak_gib      ~ a * params^alpha * ctx^beta

and draws two panels (time vs context, one line per size; memory vs context) per architecture.
Pure matplotlib + stdlib, no repo imports:

    uv run --no-project --with matplotlib python experiments/diagnostics/speedbench_fit.py \
        speedbench_out/*.json --out speedbench_scaling.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys


def fit_power(rows, ykey):
    """log y = c + alpha log params + beta log ctx, by normal equations."""
    pts = [(math.log(r["params"]), math.log(r["ctx"]), math.log(r[ykey]))
           for r in rows if not r.get("oom") and r.get(ykey)]
    if len(pts) < 4:
        return None
    n = len(pts)
    sx = sum(p for p, _, _ in pts); sz = sum(z for _, z, _ in pts); sy = sum(y for _, _, y in pts)
    sxx = sum(p * p for p, _, _ in pts); szz = sum(z * z for _, z, _ in pts)
    sxz = sum(p * z for p, z, _ in pts); sxy = sum(p * y for p, _, y in pts)
    szy = sum(z * y for _, z, y in pts)
    # solve [[n,sx,sz],[sx,sxx,sxz],[sz,sxz,szz]] [c,a,b] = [sy,sxy,szy]
    import itertools
    A = [[n, sx, sz], [sx, sxx, sxz], [sz, sxz, szz]]
    b = [sy, sxy, szy]
    for i in range(3):                                    # gaussian elimination
        piv = max(range(i, 3), key=lambda r: abs(A[r][i]))
        A[i], A[piv], b[i], b[piv] = A[piv], A[i], b[piv], b[i]
        for r in range(i + 1, 3):
            f = A[r][i] / A[i][i]
            for c in range(3):
                A[r][c] -= f * A[i][c]
            b[r] -= f * b[i]
    x = [0.0] * 3
    for i in (2, 1, 0):
        x[i] = (b[i] - sum(A[i][c] * x[c] for c in range(i + 1, 3))) / A[i][i]
    return dict(alpha_params=round(x[1], 3), beta_ctx=round(x[2], 3), n=n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default="speedbench_scaling.png")
    args = p.parse_args()
    rows = [r for f in args.files for r in json.load(open(f))]
    ok = [r for r in rows if not r.get("oom")]
    ooms = [r for r in rows if r.get("oom")]
    print(f"{len(ok)} cells, {len(ooms)} OOM: {[(r['arch'], r['size'], r['ctx']) for r in ooms]}")
    for arch in ("ssa", "tx"):
        sub = [r for r in ok if r["arch"] == arch]
        for ykey, label in (("ms_per_ktok", "time/ktok"), ("peak_gib", "peak mem")):
            fit = fit_power(sub, ykey)
            if fit:
                print(f"  {arch:3s} {label:9s} ~ params^{fit['alpha_params']} * ctx^{fit['beta_ctx']}"
                      f"   (n={fit['n']})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TEAL, NAVY = "#0e9594", "#16425b"
    sizes = sorted({r["size"] for r in ok}, key=lambda s: min(r["params"] for r in ok if r["size"] == s))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    for ax, ykey, ylab in ((axes[0], "ms_per_ktok", "training time per 1000 tokens (ms)"),
                           (axes[1], "peak_gib", "peak CUDA memory (GiB)")):
        for arch, color in (("ssa", TEAL), ("tx", NAVY)):
            for i, size in enumerate(sizes):
                pts = sorted((r["ctx"], r[ykey]) for r in ok
                             if r["arch"] == arch and r["size"] == size and r.get(ykey))
                if not pts:
                    continue
                ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", ms=3.5,
                        lw=1.4, color=color, alpha=0.35 + 0.65 * i / max(1, len(sizes) - 1),
                        label=f"{arch.upper()} {size}" if True else None)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("context length (tokens)"); ax.set_ylabel(ylab)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=6.5, ncol=2, framealpha=0.9)
    fig.suptitle("SSA (teal) vs transformer (navy): one production training step, "
                 "grad-checkpointed, eager SSA sweep", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
