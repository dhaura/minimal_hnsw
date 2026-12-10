#!/usr/bin/env python3
"""Plot the speedup of the distance-gap stop and of the patience stop over no stop, at matched recall.

Dimension overlap pruning is on in every series (the tuned K pair, as in the final method). The data is
results/ablation/stops_<ds>_rep_avg.json (from analyze_stops.py), the mean of three independent jobs per dataset.
Each job builds one graph per efC (200 and 1600;
M 32, alpha 0.85, 384 B slots, seeds 8:4) and sweeps beta 2-8 and a dense ef grid. Each rule is shown at its best
parameter per recall (gap G 0.05-0.3, patience P 32-512), and recall is drawn up to RECALL_MAX. It also writes
fig_stops.tsv.

Usage:
    module load python/3.13-26.11.0
    python fig_stops.py    # -> results/figures/fig_stops/ and fig_stops.tsv
"""
import json

import pandas as pd

from paper_style import BLACK, BLUE, WINE, DATASET, OUT, RECALL_MAX, panels, recall_axis, save_panels

SRC = OUT.parent / "ablation"
PRUNED = "gate (tuned K)"  # JSON key of the runs with dimension overlap pruning on
RULES = {"gap": dict(label="Distance Gap Stop", color=BLUE, marker="s", ls="--"),
         "patience": dict(label="Patience", color=WINE, marker="D", ls="-.")}


def main():
    fig, axes = panels(1, 2)
    rows = []
    for i, (ax, ds) in enumerate(zip(axes, DATASET)):
        d = json.load(open(SRC / f"stops_{ds}_rep_avg.json"))
        keep = [j for j, r in enumerate(d["recall"]) if r <= RECALL_MAX]
        x = [d["recall"][j] for j in keep]
        none = [d[PRUNED]["none"][j][0] for j in keep]
        for rule, sty in RULES.items():
            q = [d[PRUNED][rule][j] for j in keep]
            y = [a[0] / b for a, b in zip(q, none)]
            ax.plot(x, y, label=sty["label"], color=sty["color"], marker=sty["marker"], ls=sty["ls"],
                    markerfacecolor="white", markeredgewidth=0.9, markersize=3.8, lw=1.1)
            rows += [dict(dataset=ds, rule=rule, recall=r, speedup_vs_no_stop=v, param=p[1])
                     for r, v, p in zip(x, y, q)]
        ax.axhline(1.0, color=BLACK, lw=0.6)
        recall_axis(ax, x[0] - 0.003, [0.92, 0.96, 1.00])
        ax.set_xlabel("Recall@10")
        ax.set_ylabel("Speedup over no stop")
    h, lab = axes[0].get_legend_handles_labels()
    save_panels(fig, axes, "fig_stops", list(DATASET), legend=(h, lab, 2))
    pd.DataFrame(rows).to_csv(OUT / "fig_stops.tsv", sep="\t", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
