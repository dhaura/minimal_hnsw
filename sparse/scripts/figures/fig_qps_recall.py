#!/usr/bin/env python3
"""Plot throughput against recall for our method and the baselines (the paper version of the final sweep's fig1).

It writes one file per dataset (fig_qps_recall_<ds>) and a shared legend (fig_qps_recall_legend). The data is 
the Pareto fronts make_final_figures.sh wrote for the final sweep at 384 B slots, with pruning
K tuned per recall (results/final_sweep/figures_<ds>_<tag>/pareto_vs_baselines.csv). COGS is every configuration of
the final sweep (Model SparseHNSW in the CSVs); each baseline comes from its own sweep. Every method ran on 64
threads, and on 128 threads on msmarco_v2_splade, as its baselines did.

Only recall from XMIN to RECALL_MAX (0.99) is drawn. For each method the script keeps the fastest measured point in
each 0.01 recall bin, plus its highest-recall point, with no interpolation. It also writes fig_qps_recall.tsv.

Usage:
    module load python/3.13-26.11.0
    python fig_qps_recall.py    # -> results/figures/fig_qps_recall_{<ds>,legend}.{pdf,png} and fig_qps_recall.tsv
"""
import pandas as pd
from matplotlib.ticker import LogLocator

from paper_style import METHOD, OUT, RECALL_MAX, SUB_W, TEXT_W, method_line, panels, recall_axis, save_panels

SRC = OUT.parent / "final_sweep"
FRONTS = {"msmarco_full": "figures_msmarco_full_k8-16_s384", "nq_splade": "figures_nq_splade_k16-24_s384",
          "msmarco_v2_splade": "figures_msmarco_v2_splade_k8-16"}  # v2: efC 200 and 800
XMIN, BIN = 0.80, 0.01


def front(ds):
    d = pd.read_csv(SRC / FRONTS[ds] / "pareto_vs_baselines.csv")
    d = d[(d.Recall >= XMIN) & (d.Recall <= RECALL_MAX)]
    out = {}
    for m, g in d.groupby("Model"):
        b = g.loc[g.groupby((g.Recall / BIN).astype(int)).QPS.idxmax()]
        b = pd.concat([b, g.loc[[g.Recall.idxmax()]]]).drop_duplicates()
        out[m] = b.sort_values("Recall")[["Recall", "QPS"]]
    return out


def main():
    rows, h, lab = [], [], []
    fig, axes = panels(1, 3, w=SUB_W / 1.13, h=1.8 / 1.08)
    for ax, ds in zip(axes, FRONTS):  # one file per dataset + the full figure (save_panels)
        f = front(ds)
        for m in METHOD:  # fixed order = legend order
            if m in f:
                method_line(ax, f[m].Recall, f[m].QPS, m, markersize=4.5)
                rows += [dict(dataset=ds, method=m, recall=r, qps=q) for r, q in f[m].itertuples(index=False)]
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10))
        recall_axis(ax, XMIN - 0.005, [0.80, 0.90, 1.00])
        ax.set_xlabel("Recall@10")
        ax.set_ylabel("QPS")
        if len(ax.get_lines()) > len(h):
            h, lab = ax.get_legend_handles_labels()
    save_panels(fig, axes, "fig_qps_recall", list(FRONTS), legend=(h, lab, len(h)), legend_w=TEXT_W)
    pd.DataFrame(rows).to_csv(OUT / "fig_qps_recall.tsv", sep="\t", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
