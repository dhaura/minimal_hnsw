#!/usr/bin/env python3
"""Plot index build time per method at recall 0.90, 0.95 and 0.99 (grouped bars, log minutes).

It writes one file per dataset (fig_buildtime_<ds>) and a shared legend (fig_buildtime_legend); LaTeX letters the
subfigures. The numbers are those of tab_buildtime.tex: the build time of the index behind the fastest measured point
with recall >= r, which is the point fig_qps_recall shows there. A missing bar means there was no run (PyANNS on
MS MARCO v2). Each method's bars carry their own hatch, so they stay readable in black-and-white print.

It reads results/figures/tab_buildtime.tsv, so run tab_buildtime.py first.

Usage:
    module load python/3.13-26.11.0
    python tab_buildtime.py && python fig_buildtime.py    # -> results/figures/fig_buildtime_{<ds>,legend}.{pdf,png}
"""
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from paper_style import BLACK, BLUE, METHOD, OUT, OURS, SUB_W, TEXT_W, panels, plt, save_panels

DATASETS = ["msmarco_full", "nq_splade", "msmarco_v2_splade"]
RECALLS = [0.90, 0.95, 0.99]
# fill, hatch per method (GrassRMA is black in line plots; as a bar it is hollow so it does not merge with ours)
BAR = {OURS: (BLUE, ""), "SEISMIC": (METHOD["SEISMIC"]["color"], "////"),
       "kANNolo": (METHOD["kANNolo"]["color"], "\\\\\\\\"), "PyANNS": (METHOD["PyANNS"]["color"], "...."),
       "SINDI": (METHOD["SINDI"]["color"], "----"), "GrassRMA": ("white", "xxxx")}
# Larger than PANEL_RC (10 / 9 / 9.5 pt): three dense bar panels across the text width read smaller than the
# two-panel figures at the same point size (user, 2026-11-18). Text stays black (paper_style rcParams).
FS_LABEL, FS_TICK, FS_LEGEND = 12, 11, 11.5


def main():
    t = pd.read_csv(OUT / "tab_buildtime.tsv", sep="\t")
    # graph methods first, the two inverted-index methods (SEISMIC, SINDI) together at the right end of each group
    methods = [m for m in [OURS, "kANNolo", "PyANNS", "GrassRMA", "SEISMIC", "SINDI"] if m in set(t.method)]
    w = 0.84 / len(methods)
    plt.rcParams["hatch.linewidth"] = 0.5
    fig, axes = panels(1, 3, w=SUB_W / 1.13, h=1.8 / 1.08)
    for ax, ds in zip(axes, DATASETS):  # one file per dataset + the full figure (save_panels)
        for j, m in enumerate(methods):
            y = [t[(t.dataset == ds) & (t.method == m) & np.isclose(t.recall, r)].index_sec for r in RECALLS]
            y = [v.iloc[0] / 60 if len(v) else np.nan for v in y]
            fill, hatch = BAR[m]
            ax.bar(np.arange(3) + (j - (len(methods) - 1) / 2) * w, y, w, color=fill, hatch=hatch,
                   edgecolor=BLACK, linewidth=0.5, zorder=2)
        ax.set_yscale("log")
        ax.set_ylim(0.2, 4000)  # same range in every panel, so the panels compare directly
        ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(range(3), [f"{r:.2f}" for r in RECALLS])
        ax.tick_params(axis="x", length=0)
        ax.tick_params(labelsize=FS_TICK)
        ax.set_xlabel("Recall@10", fontsize=FS_LABEL)
        ax.set_ylabel("Build time (min)", fontsize=FS_LABEL)
    h = [Patch(facecolor=BAR[m][0], hatch=BAR[m][1], edgecolor=BLACK, linewidth=0.5) for m in methods]
    save_panels(fig, axes, "fig_buildtime", list(DATASETS), legend=(h, [METHOD[m]["label"] for m in methods],
                len(methods)), legend_w=TEXT_W,
                legend_kw=dict(fontsize=FS_LEGEND, handlelength=1.6, columnspacing=0.9))


if __name__ == "__main__":
    main()
