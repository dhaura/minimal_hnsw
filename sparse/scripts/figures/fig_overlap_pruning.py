#!/usr/bin/env python3
"""Plot query overlap and what dimension overlap pruning keeps, on MS MARCO v1, in two panels.

Panel (a) shows counts per value on a log axis: data vectors by their number of nonzeros, and query-data pairs by
shared nonzeros, over every query and every data vector (estimated from 100k sampled data vectors, scaled to the
collection) and over the candidates the search scores. The lines are smoothed by a geometric mean over 7 values; the
legend above the axes gives each curve's mean, computed from the raw counts. A per-query normalization looked the
same on the log axis.

Panel (b) shows the share of the candidates added to the candidate list that pruning with top-K would still add. It
takes every neighbor added once the result list is full (where the pruning acts) in a search without pruning, and
counts it as kept with K if one of its K heaviest terms is a query term, for K = 4..32. The share is cumulative in K
by construction. Both panels use the search with no pruning and no early stop, at the ef nearest recall 0.98.

The data is results/motivation/overlap_msmarco_full/dataset_hist.tsv (motivation/dataset_overlap.py) and the ov_<n>
and <class>_first_<r> columns of results/motivation/outcome_msmarco_full_firsthit/*.outcome.csv. It
also writes fig_overlap_pruning.tsv.

Usage:
    module load python/3.13-26.11.0
    python fig_overlap_pruning.py          # -> results/figures/fig_overlap_pruning/fig_overlap_pruning_{a,b}
    python fig_overlap_pruning.py <tag>    # the search data from a rerun with OUT_TAG=<tag>
"""
import re
import sys

import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator, NullFormatter

from paper_style import BLUE, OUT, PINK, SUB_W, WINE, panels, save_panels

SRC = OUT.parent / "motivation"
DS = "msmarco_full"
TAG = sys.argv[1] if len(sys.argv) > 1 else "firsthit"  # search data from outcome_<DS>_<TAG>/
TARGET = 0.98  # recall of the search
CUT = 0.995  # panel (a) x axis stops where this share of the data vectors is covered
KS = list(range(4, 33, 4))  # panel (b) pruning K values (markers); the line runs through every K in between
ADDED = ("unexpanded", "expanded", "returned")  # outcome classes added to the candidate list
STYLE = {  # panel (a) series: color, line style, width (the dotted line a little thicker)
    "Data Vectors": (BLUE, "-", 1.3), "Query ∩ Data": (PINK, (0, (5, 1.5, 1, 1.5)), 1.3),
    "Query ∩ Cand.": (WINE, (0, (1, 1)), 1.6),
}
HALF = 3  # panel (a) lines: moving geometric mean over +-HALF values


def smooth(counts):
    """Counts per value, smoothed: geometric mean over +-HALF values (fewer at the ends, as many on both sides, so the
    end values stay as they are); empty values are skipped."""
    lc = np.log(counts, out=np.zeros(len(counts)), where=counts > 0)
    ok, n = (counts > 0).astype(float), len(counts)
    win = [slice(i - r, i + r + 1) for i in range(n) for r in [min(HALF, i, n - 1 - i)]]
    return np.array([np.exp(lc[w].sum() / ok[w].sum()) if ok[w].sum() else np.nan for w in win])


def main():
    h = pd.read_csv(SRC / f"overlap_{DS}" / "dataset_hist.tsv", sep="\t")
    get = lambda s: h[h.series == s].sort_values("value")["count"].to_numpy(float)
    docs, pairs = get("doc_nnz"), get("query_doc")
    pairs *= docs.sum() * get("query_nnz").sum() / pairs.sum()  # sampled pairs -> pairs over the whole collection
    d = pd.read_csv(sorted((SRC / f"outcome_{DS}_{TAG}").glob("*.outcome.csv"))[0])
    row = d[d.Model == "SparseHNSW"].pipe(lambda t: t.loc[(t.recall - TARGET).abs().idxmin()])
    ef, rec = re.search(r"\bef=(\d+)", row.Params)[1], row.recall
    cand = np.array([row[f"ov_{i}"] for i in range(256)], float)
    first = sum(np.array([row[f"{c}_first_{r}"] for r in range(33)], float) for c in ADDED)
    kept = 100 * np.cumsum(first)[:32] / first.sum()  # kept[K - 1]: share added with a query term in the top K

    fig, (a, b) = panels(1, 2, w=SUB_W / 1.13, h=1.8 / 1.08)
    rows = []
    for (label, (color, ls, lw)), counts in zip(STYLE.items(), (docs, pairs, cand)):
        n = int(np.flatnonzero(counts)[-1]) + 1
        y = smooth(counts[:n])
        mean = (np.arange(n) * counts[:n]).sum() / counts.sum()  # of the raw counts
        a.plot(np.arange(n), y, color=color, ls=ls, lw=lw, label=f"{label} (μ = {mean:.1f})")
        print(f"{label}: mean {mean:.2f}")
        rows += [dict(panel="a", series=label, x=v, value=c, smoothed=s) for v, (c, s) in enumerate(zip(counts[:n], y))]
    a.set_yscale("log")
    a.set_ylim(0.3, 1e11)  # the legend is above the axes, so no room needed for it
    a.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xlim(-0.5, int(np.searchsorted(np.cumsum(docs) / docs.sum(), CUT)) + 1)
    a.set_xlabel("Nonzeros")
    a.set_ylabel("Count")
    a.legend(loc="lower left", bbox_to_anchor=(-0.34, 1.0), fontsize=8.5, handlelength=1.6, handletextpad=0.5,
             borderaxespad=0.1, labelspacing=0.25)  # above the axes: the labels with their means are too wide inside

    k = np.arange(KS[0], KS[-1] + 1)
    b.plot(k, kept[k - 1], color=BLUE, marker="o", ls="-", markerfacecolor="white", markeredgewidth=1.0,
           markevery=[K - KS[0] for K in KS], clip_on=False)
    rows += [dict(panel="b", series="Candidates kept", x=K, value=kept[K - 1]) for K in range(1, 33)]
    b.set_xlim(KS[0], KS[-1])
    b.set_xticks(KS)
    b.set_ylim(70, 100)
    b.set_yticks([70, 80, 90, 100])
    b.set_xlabel("Pruning top-K")
    b.set_ylabel("Candidates kept (%)")

    save_panels(fig, (a, b), "fig_overlap_pruning", ["a", "b"])
    pd.DataFrame(rows).assign(ef=ef, recall=rec).to_csv(OUT / "fig_overlap_pruning.tsv", sep="\t", index=False,
                                                        float_format="%.4f")
    print(f"search at ef={ef}, recall {rec:.4f}; candidates kept at K=" +
          ", ".join(f"{K}: {kept[K - 1]:.2f}%" for K in KS))


if __name__ == "__main__":
    main()
