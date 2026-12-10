#!/usr/bin/env python3
"""Plot the distance-kernel microbenchmark (ablation step B5): ns per distance call against working-set size.

The data is the bench_distance working-set sweep in results/ablation/kernel_bench_<ds>_s384.json (from
analyze_kernel_bench.py). Each kernel ran on one core with
local memory, alpha 0.85, random rows in batches of 32 like a neighbor list, and one repetition per size; the last
point is the whole base. The kernels are the merge (sorted query, merge join), the dense query with fp16 rows, packed
u8 rows, and u8 rows in 384 B slots. The memory floor is the time to read the same rows without arithmetic.

Usage:
    module load python/3.13-26.11.0
    python fig_kernels.py    # -> results/figures/fig_kernels_{<ds>,legend}.{pdf,png} and fig_kernels.tsv
"""
import json

import pandas as pd
from matplotlib.ticker import LogLocator, NullFormatter

from paper_style import DATASET, KERNEL, OUT, method_line, panels, plt, save_panels

SRC = OUT.parent / "ablation"
# inline<K> in the bench is a per-call cost at the random-row pass rate, not the search rate: not plotted.
SERIES = ["merge", "dense-fp16", "packed", "slots", "floor-mem"]


def main():
    fig, axes = panels(1, 2)
    rows = []
    for i, (ax, ds) in enumerate(zip(axes, DATASET)):
        sw = json.load(open(SRC / f"kernel_bench_{ds}_s384.json"))["sweep"]
        n = sorted(sw, key=int)
        x = [int(r) for r in n]
        for k in SERIES:
            y = [sw[r][k][0] for r in n]
            method_line(ax, x, y, k, styles=KERNEL)
            rows += [dict(dataset=ds, kernel=k, rows=xr, ns_per_call=v) for xr, v in zip(x, y)]
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([1e3, 1e4, 1e5, 1e6])
        ax.set_xlabel("Rows in working set")
        ax.set_ylabel("Time per call (ns)")
    axes[0].set_ylim(0, 1.05 * max(r["ns_per_call"] for r in rows))
    h, lab = axes[0].get_legend_handles_labels()
    save_panels(fig, axes, "fig_kernels", list(DATASET), legend=(h, lab, 3))
    pd.DataFrame(rows).to_csv(OUT / "fig_kernels.tsv", sep="\t", index=False, float_format="%.1f")


if __name__ == "__main__":
    main()
