#!/usr/bin/env python3
"""Plot the ablation ladder R0-R4 as QPS-recall curves (one panel per dataset), with a LaTeX table at fixed recalls.

The data is the same-job ladder CSVs in results/ablation/<LADDER[ds]>/ (run_ladder_perlmutter.sh): one graph per efC
(200 and 1600), beta 2-8, no early stop. A rung's QPS at recall r is its best fixed-ef curve over efC and beta,
interpolated in log QPS (analyze_ladder.best). R4 is dimension overlap pruning, the best over the tuned K pair. Each
rung is drawn only from the lowest recall it reaches; table cells below that are marked, because seeds plus ef 10
already exceed that recall.

It writes fig_ladder_curves_{<ds>,legend}.{pdf,png} (one file per dataset), fig_ladder_curves.tsv and tab_ladder.tex.

Usage:
    module load python/3.13-26.11.0
    python fig_ladder_curves.py    # -> results/figures/
"""
import sys

import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from paper_style import KNAME, DATASET, KERNEL, OUT, RECALL_MAX, method_line, panels, plt, recall_axis, save_panels

sys.path.insert(0, str(OUT.parents[1] / "ablation"))
import analyze_ladder as lad  # noqa: E402

LADDER = {"msmarco_full": "ladder_msmarco_full_k8-16_s384", "nq_splade": "ladder_nq_splade_k16-24_s384"}  # 384 B slots
RUNGS = [("R0", "merge", ["merge"]), ("R1", "dense-fp16", ["dense-fp16"]), ("R2", "packed", ["packed"]),
         ("R3", "slots", ["slots"]), ("R4", "inline16", ["inline8", "inline16", "inline24"])]  # style key, layouts
GRID = np.round(np.arange(0.90, RECALL_MAX + 1e-9, 0.0025), 4)
TABLE_R = [0.92, 0.95, 0.99]  # 0.90 is below every rung's lowest reached recall (0.912-0.920; seeds + ef 10)


def load(ds):
    files = sorted((lad.RES / LADDER[ds]).glob(f"ladder_{ds}_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = pd.concat([df, df.Params.apply(lad.parse)], axis=1)
    df["JobID"] = df.JobID.fillna(0)
    return df[df.gap < 0]


def main():
    fig, axes = panels(1, 2)
    rows, tab = [], {}
    for i, (ax, ds) in enumerate(zip(axes, DATASET)):
        df = load(ds)
        for code, key, lays in RUNGS:
            sub = df[df.rung.isin(lays)]
            floor = sub.Recall.min()
            q = np.array([lad.best(sub, r) for r in GRID])
            keep = GRID >= floor
            method_line(ax, GRID[keep], q[keep], key, styles=KERNEL, markevery=4)
            rows += [dict(dataset=ds, rung=code, recall=r, qps=v) for r, v in zip(GRID[keep], q[keep])]
            tab[(ds, code)] = [(lad.best(sub, r), r < floor) for r in TABLE_R]
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(bottom=12e3)  # keeps the 20k label clear of the 0.90 recall label
        recall_axis(ax, 0.90, [0.90, 0.95, 1.00])
        ax.set_xlabel("Recall@10")
        ax.set_ylabel("QPS")
    yt = [2e4, 5e4, 1e5, 2e5, 4e5]
    for ax in axes:  # no shared y axis any more: every panel gets the ticks
        ax.set_yticks(yt, [f"{v / 1e3:.0f}k" for v in yt])
    h, lab = axes[0].get_legend_handles_labels()
    save_panels(fig, axes, "fig_ladder_curves", list(DATASET), legend=(h, lab, 3))
    pd.DataFrame(rows).to_csv(OUT / "fig_ladder_curves.tsv", sep="\t", index=False, float_format="%.4f")
    write_table(tab)


def write_table(tab):
    names = {code: KNAME[key] for code, key, _ in RUNGS}
    cols = " & ".join(f"{r:.2f}" for r in TABLE_R)
    L = [r"\begin{tabular}{l" + "r" * 2 * len(TABLE_R) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{{len(TABLE_R)}}}{{c}}{{{DATASET[d]['label']}}}" for d in DATASET)
         + r" \\", r"Recall@10 & " + cols + " & " + cols + r" \\", r"\midrule"]
    for code, _, _ in RUNGS:
        cells = []
        for ds in DATASET:
            base = tab[(ds, "R0")]
            for (q, below), (q0, _) in zip(tab[(ds, code)], base):
                c = f"{q / 1e3:.0f}k" + ("" if code == "R0" else f" ({q / q0:.2f}$\\times$)")
                cells.append(c + (r"$^\dagger$" if below else ""))
        L.append(f"{names[code]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", "% QPS (64 threads) and speedup over SS-HC at matched recall, no early stop.",
          "% dagger: recall below the rung's lowest reached point; value = QPS at that point."]
    (OUT / "tab_ladder.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
