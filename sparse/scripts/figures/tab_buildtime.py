#!/usr/bin/env python3
"""Make the table of index build time per method at recall 0.90, 0.95 and 0.99 (LaTeX and TSV).

For each method, dataset and recall r, it takes the index behind the fastest measured point with recall >= r (the
point the throughput figure shows there) and reports its build time (IndexSec; for ours, pruning + graph + u8 slots +
seed table, without loading). The TSV also gives the cheapest build of any index that reaches r. Our configurations
come from the raw sweep CSVs (full_sweep_<...>/), not only from our front. Every method ran on 64 threads, and on 128
threads on msmarco_v2_splade.

The data is all_points_vs_baselines.csv of the final-sweep fronts, as for fig_qps_recall. Some runs loaded a saved
index (IndexSec 0 or a few seconds), so their build times are fixed up:
  kANNolo m32 efC200 (msmarco_full, nq_splade): the fresh build in results/baselines/build_time/<ds>_kannolo_*.csv
  PyANNS: per graph (Params graph=...), the IndexSec of the run that built it (the largest one recorded). A graph that
          was only ever loaded (largest < 60 s: base_full, R32_L200) has no build time.

Usage:
    module load python/3.13-26.11.0
    python tab_buildtime.py    # -> results/figures/tab_buildtime.{tex,tsv}
"""
import pandas as pd

from paper_style import LABEL, METHOD, OUT

SRC = OUT.parent / "final_sweep"
FIX = OUT.parent / "baselines" / "build_time"
FRONTS = {"msmarco_full": "figures_msmarco_full_k8-16_s384", "nq_splade": "figures_nq_splade_k16-24_s384",
          "msmarco_v2_splade": "figures_msmarco_v2_splade_k8-16"}
RECALLS = [0.90, 0.95, 0.99]


def load(ds):
    d = pd.read_csv(SRC / FRONTS[ds] / "all_points_vs_baselines.csv")
    # ours: every configuration of the sweep (all_points keeps only our front, which hides cheaper slower indexes)
    raw = pd.concat([pd.read_csv(f) for f in sorted((SRC / FRONTS[ds].replace("figures_", "full_sweep_")).glob("*.csv"))])
    d = pd.concat([d[d.Model != "SparseHNSW"], raw.assign(Model="SparseHNSW")], ignore_index=True)
    kan = d.Model.eq("kANNolo") & d.Params.str.contains(r"\bm=32 efC=200\b")
    fixes = sorted(FIX.glob(f"{ds}_kannolo_*.csv"))
    if fixes:
        d.loc[kan, "IndexSec"] = pd.read_csv(fixes[-1]).IndexSec.max()
    elif (kan & (d.IndexSec < 1)).any():
        d.loc[kan, "IndexSec"] = float("nan")  # loaded index, no fresh build yet
    py = d.Model.eq("PyANNS")
    if py.any():
        g = d.loc[py, "Params"].str.extract(r"graph=(\S+)")[0]
        d.loc[py, "IndexSec"] = d.loc[py, "IndexSec"].groupby(g).transform("max")
        d.loc[py & (d.IndexSec < 60), "IndexSec"] = float("nan")  # graph only ever loaded here: build time unknown
    return d


def main():
    rows = []
    for ds in FRONTS:
        d = load(ds)
        for r in RECALLS:
            s = d[d.Recall >= r]
            for m, g in s.groupby("Model"):
                f = g.loc[g.QPS.idxmax()]
                rows.append(dict(dataset=ds, recall=r, method=m, index_sec=f.IndexSec, qps=f.QPS, point_recall=f.Recall,
                                 params=f.Params, cheapest_index_sec=g.IndexSec.min()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "tab_buildtime.tsv", sep="\t", index=False, float_format="%.4f")
    methods = [m for m in METHOD if m in set(t.method)]
    cell = lambda v: "--" if v != v else (f"{v / 60:.0f}" if v >= 600 else f"{v / 60:.1f}")
    cols = " & ".join(f"{r:.2f}" for r in RECALLS)
    L = [r"\begin{tabular}{l" + "r" * 3 * len(FRONTS) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{LABEL[ds]}}}" for ds in FRONTS) + r" \\",
         "Recall@10 & " + " & ".join([cols] * len(FRONTS)) + r" \\", r"\midrule"]
    for m in methods:
        v = [t[(t.dataset == ds) & (t.recall == r) & (t.method == m)].index_sec for ds in FRONTS for r in RECALLS]
        L.append(f"{METHOD[m]['label']} & " + " & ".join(cell(x.iloc[0]) if len(x) else "--" for x in v) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          "% Build time in minutes of the index behind the fastest point at recall >= r; -- = no run / not reached."]
    (OUT / "tab_buildtime.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
