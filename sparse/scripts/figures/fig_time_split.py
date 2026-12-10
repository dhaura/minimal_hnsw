#!/usr/bin/env python3
"""Plot where the query time goes on each ladder rung: distance, pruning check and traversal (ablation step C1).

The data is the record/replay profile of step C1 in results/ablation/time_split_<ds>_s384.json (from
analyze_time_split.py, 384 B slots). Each dataset has one
job and one graph (efC 200), replayed on 64 threads, with each rung at the ef that reaches recall 0.98. Pruning uses
K = 16 on both datasets, in the same job as the other rungs (the tuned-K job is a separate build). The rungs are the
merge, the dense query with fp16 rows, packed u8 rows, u8 slots, and slots plus dimension overlap pruning. It also
writes fig_time_split.tsv.

Usage:
    module load python/3.13-26.11.0
    python fig_time_split.py    # -> results/figures/fig_time_split_{<ds>,legend}.{pdf,png} and fig_time_split.tsv
"""
import json

import numpy as np
import pandas as pd

from paper_style import KNAME, BLACK, BLUE, DATASET, OUT, WINE, panels, plt, save_panels

SRC = OUT.parent / "ablation"
RECALL, THREADS = "0.98", "64"
RUNGS = [(k, KNAME[k]) for k in ("merge", "dense-fp16", "packed", "slots", "inline16")]
PARTS = [("dist_us", "Distance", dict(facecolor=BLUE)),
         ("gate_us", "Pruning Check", dict(facecolor=WINE, hatch="....")),
         ("trav_us", "Traversal", dict(facecolor="white"))]


def main():
    plt.rcParams["hatch.linewidth"] = 0.6
    fig, axes = panels(1, 2)
    y, rows = np.arange(len(RUNGS))[::-1], []
    for i, (ax, ds) in enumerate(zip(axes, DATASET)):
        s = json.load(open(SRC / f"time_split_{ds}_s384.json"))["split"][RECALL][THREADS]
        left = np.zeros(len(RUNGS))
        for key, lab, sty in PARTS:
            v = np.array([s[r][key] for r, _ in RUNGS]) / 1000  # ms
            ax.barh(y, v, 0.65, left=left, label=lab, edgecolor=BLACK, linewidth=0.6, **sty)
            left += v
        rows += [dict(dataset=ds, rung=r, ef=s[r]["ef"], recall=s[r]["recall"], **{k: s[r][k] for k, _, _ in PARTS})
                 for r, _ in RUNGS]
        ax.set_yticks(y, [lab for _, lab in RUNGS])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 4)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xlabel("Time per query (ms)")
    h, lab = axes[0].get_legend_handles_labels()
    save_panels(fig, axes, "fig_time_split", list(DATASET), legend=(h, lab, 3))
    pd.DataFrame(rows).to_csv(OUT / "fig_time_split.tsv", sep="\t", index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
