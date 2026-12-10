#!/usr/bin/env python3
"""Plot the speedup of dimension overlap pruning (SD-QF-P) over slots without it (SD-QF) at matched recall, per K.

The data is results/ablation/gate_k_<ds>_s384_rep_avg.json (from analyze_pruning_k.py), the mean of three independent
jobs per dataset. Each job builds one graph per
efC (200 and 1600) and sweeps beta 2-8 and a dense ef grid with 384 B slots and no early stop. QPS at matched recall
is the best fixed-ef curve, interpolated in log QPS (analyze_ladder.py). K = 30 is the largest K whose IDs fit in slot
line 0 (4 + 2K <= 64 B), so K = 32 can spill into line 1.

Usage:
    module load python/3.13-26.11.0
    python fig_pruning_k.py    # -> results/figures/fig_pruning_k/ and fig_pruning_k.tsv
"""
import json

import numpy as np
import pandas as pd

from paper_style import KNAME, BLACK, BLUE, DATASET, OUT, RECALL_MAX, GREEN, INDIGO, WINE, panels, plt, recall_axis, save_panels

SRC = OUT.parent / "ablation"
R = [0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995]  # analyze_ladder.R
PRUNE_K = {8: dict(color=BLUE, marker="s", ls="--"), 16: dict(color=WINE, marker="^", ls="-"),
           24: dict(color=INDIGO, marker="D", ls="-."), 32: dict(color=GREEN, marker="o", ls=":")}


def main():
    fig, axes = panels(1, 2)
    keep = [i for i, r in enumerate(R) if r <= RECALL_MAX]
    x, rows = np.array(R)[keep], []
    for i, (ax, ds) in enumerate(zip(axes, DATASET)):
        q = json.load(open(SRC / f"gate_k_{ds}_s384_rep_avg.json"))["qps"]["nostop"]
        base = np.array(q["slots"])[keep]
        for k, sty in PRUNE_K.items():
            s = np.array(q[f"inline{k}"])[keep] / base
            ax.plot(x, s, label=f"K = {k}", markerfacecolor="white", markeredgewidth=0.9, markersize=3.5,
                    lw=1.1, **sty)
            rows += [dict(dataset=ds, K=k, recall=r, speedup_vs_no_pruning=v) for r, v in zip(x, s)]
        ax.axhline(1.0, color=BLACK, lw=0.6)
        recall_axis(ax, x[0] - 0.003, [0.92, 0.96, 1.00])
        ax.set_xlabel("Recall@10")
        ax.set_ylabel(f"Speedup over {KNAME['slots']}")
    h, lab = axes[0].get_legend_handles_labels()
    save_panels(fig, axes, "fig_pruning_k", list(DATASET), legend=(h, lab, 4))
    pd.DataFrame(rows).to_csv(OUT / "fig_pruning_k.tsv", sep="\t", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
