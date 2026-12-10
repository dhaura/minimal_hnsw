#!/usr/bin/env python3
"""Plot the motivation figure: which scored neighbors share query terms, and how many of them the search keeps.

Of the neighbors a search scores once its result list is full, it counts how many share 0, 1, 2, ... query terms with
their 16 heaviest terms, and how often each group is added to the candidate list. There is one panel per dataset,
with grouped bars per hit count: Scored Neighbors is the share of all scored neighbors with that hit count, and Added
to Candidates is the share of that hit count's neighbors added to the candidate list. Hit counts 0-10 cover at least
99.9% of the scored neighbors.

The data is the outcome counts in results/motivation/outcome_<ds>/*.outcome.csv (M32,
efC 200, alpha 0.85, beta 3, seeds 8:4, no dimension overlap pruning), at the ef nearest recall 0.98 (ef 400 and
recall 0.979 on MS MARCO v1, ef 300 and recall 0.982 on NQ). It also writes fig_motivation.tsv.

Usage:
    module load python/3.13-26.11.0
    python fig_motivation.py          # -> results/figures/fig_motivation/ and fig_motivation.tsv
    python fig_motivation.py rerun    # the same from a rerun (motivation/run_outcome_perlmutter.sh, OUT_TAG=rerun)
"""
import sys

import numpy as np
import pandas as pd

from paper_style import BLACK, BLUE, DATASET, OUT, PINK, panels, plt, save_panels

SRC = OUT.parent / "motivation"
TAG = sys.argv[1] if len(sys.argv) > 1 else ""  # e.g. rerun: read outcome_<ds>_rerun/ (motivation/run_outcome_perlmutter.sh)
EF = {"msmarco_full": 400, "nq_splade": 300}
K, XMAX = 16, 10
BARS = {"Scored Neighbors": dict(facecolor=BLUE), "Added to Candidates": dict(facecolor=PINK, hatch="////")}


def counts(ds):
    f = sorted((SRC / (f"outcome_{ds}_{TAG}" if TAG else f"outcome_{ds}")).glob("*.outcome.csv"))[0]
    d = pd.read_csv(f)
    row = d[(d.Model == "SparseHNSW") & (d.Params.str.contains(rf"\bef={EF[ds]}\b"))].iloc[0]
    h = {c: np.array([row[f"{c}_h{K}_{j}"] for j in range(K + 1)], float)
         for c in ("notadded", "unexpanded", "expanded", "returned")}
    added = h["unexpanded"] + h["expanded"] + h["returned"]
    return added, added + h["notadded"], float(row.recall)


def main():
    # 2026-11-19: one panel per dataset, grouped bars per hit count: share of all scored neighbors, and the share of
    # that hit count's neighbors added to the candidate list (same two quantities as the earlier line panels).
    plt.rcParams["hatch.linewidth"] = 0.6
    fig, axes = panels(1, 2)
    x, w = np.arange(XMAX + 1), 0.4
    rows = []
    for ax, ds in zip(axes, DATASET):
        added, scored, rec = counts(ds)
        share, rate = 100 * scored / scored.sum(), 100 * added / np.maximum(scored, 1)
        for off, v, (lab, sty) in zip((-w / 2, w / 2), (share, rate), BARS.items()):
            ax.bar(x + off, v[: XMAX + 1], w, label=lab, edgecolor=BLACK, linewidth=0.5, zorder=2, **sty)
        rows += [dict(dataset=ds, ef=EF[ds], recall=rec, hits=j, scored_pct=share[j], added_pct=rate[j]) for j in x]
        ax.set_xlim(-0.6, XMAX + 0.6)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 60)  # same scale in both panels
        ax.set_xlabel("Query terms in top-16")
        ax.set_ylabel("Neighbors (%)")
    save_panels(fig, axes, "fig_motivation", list(DATASET), legend=(*axes[0].get_legend_handles_labels(), 2))
    pd.DataFrame(rows).to_csv(OUT / "fig_motivation.tsv", sep="\t", index=False, float_format="%.3f")

if __name__ == "__main__":
    main()
