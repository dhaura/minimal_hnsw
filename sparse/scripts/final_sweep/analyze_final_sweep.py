#!/usr/bin/env python3
"""Make the tables for the final sweep: how much faster each feature makes the search than plain COGS.

The numbers come from run_final_sweep_perlmutter.sh, and every comparison is made inside the same jobs, so speed
differences between nodes cancel out. The series are off (no pruning and no early stop, the baseline), Gap (the
distance-gap stop), inline16 (dimension overlap pruning with top 16) and inline16+Gap. With --overlap-ks K1-K2
(pruning K tuned per dataset), every inline<K> is a series, and "best K" (+Gap) is the best curve over all K, as for
beta.

Rows come from seeded searches (8:4) and, in the lowrec runs, from unseeded ones too. Seeding is a tuning knob like
beta, so seeded and unseeded rows stay separate ef curves. Rows with a patience stop or another layout are skipped,
so CSVs from other sweeps can be read as well.

The script writes two tables:
  1. QPS at matched recall. Along each ef curve of a fixed (graph, beta, gap) configuration, QPS is interpolated
     linearly in log QPS at the target recall. A series' QPS is its best curve, and the table divides each series'
     QPS by off's.
  2. Recall and QPS ratio at the same ef on the headline graph (M32, efC 200, alpha 0.85, beta 3, gap 0.1).

Usage:
    module load python/3.13-26.11.0
    python analyze_final_sweep.py msmarco_full                     # -> results/final_sweep/final_sweep_<ds>.{md,json}
    python analyze_final_sweep.py msmarco_full --overlap-ks 8-16   # tuned K: reads full_sweep_<ds>_k8-16/
    python analyze_final_sweep.py msmarco_full --dir <csv dir> --glob '<pattern>.csv' --out <prefix>
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

R = [0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995]
RES = Path(__file__).resolve().parent.parent / "results"
KS = [16]  # --overlap-ks
HEAD = dict(M=32, efC=200, alpha=0.85, beta=3, gap=0.1)


def parse(p):
    kv = dict(t.split("=", 1) for t in p.split())
    lay, gap = kv.get("layout", ""), kv.get("gap")
    ok = "pat" not in kv and lay in [""] + [f"inline{k}" for k in KS]
    series = (lay + "+Gap" if lay else "Gap") if gap else (lay or "off")
    return pd.Series(dict(ok=ok, series=series, seeded="seedT" in kv,
                          M=int(kv["M"]), efC=int(kv["efC"]), alpha=float(kv["alpha"]), beta=int(kv["beta"]),
                          ef=int(kv["ef"]), gap=float(gap) if gap else -1.0))


def at_recall(c, r):
    """log-QPS interpolation along one ef curve (sorted by ef) at recall r; nan if never reached."""
    rec, q = c.Recall.to_list(), c.QPS.to_list()
    if rec[0] >= r:
        return q[0]
    for i in range(1, len(rec)):
        if rec[i - 1] < r <= rec[i]:
            t = (r - rec[i - 1]) / (rec[i] - rec[i - 1])
            return math.exp(math.log(q[i - 1]) + t * (math.log(q[i]) - math.log(q[i - 1])))
    return float("nan")


def series_qps(df, s, r):  # s: one series name or a list of them (best curve over all)
    best = float("nan")
    for _, c in df[df.series.isin([s] if isinstance(s, str) else s)].groupby(
            ["JobID", "series", "seeded", "M", "efC", "alpha", "beta", "gap"]):
        v = at_recall(c.sort_values("ef"), r)
        best = v if best != best or v > best else best
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--dir"), ap.add_argument("--glob"), ap.add_argument("--out"), ap.add_argument("--overlap-ks", default="16")
    a = ap.parse_args()
    ds, tag = a.dataset, "" if a.overlap_ks == "16" else f"_k{a.overlap_ks}"
    KS[:] = [int(k) for k in a.overlap_ks.split("-")]
    lays = [f"inline{k}" for k in KS]
    SERIES = ["off", "Gap"] + [x for g in lays for x in (g, g + "+Gap")]
    folder = Path(a.dir) if a.dir else RES / "final_sweep" / f"full_sweep_{ds}{tag}"
    df = pd.concat([pd.read_csv(f) for f in sorted(folder.glob(a.glob or f"final_{ds}_*.csv"))], ignore_index=True)
    df = pd.concat([df, df.Params.apply(parse)], axis=1)
    df = df[df.ok]
    q = {s: [series_qps(df, s, r) for r in R] for s in SERIES}
    last = SERIES[-1]  # inline16+Gap by default
    if len(KS) > 1:  # best curve over K; which K gives it
        for name, ss in (("best K", lays), ("best K+Gap", [g + "+Gap" for g in lays])):
            q[name] = [series_qps(df, ss, r) for r in R]
            q[name + " K"] = [max(ss, key=lambda x: -1 if series_qps(df, x, r) != series_qps(df, x, r)
                                  else series_qps(df, x, r)).replace("inline", "").replace("+Gap", "") for r in R]
        SERIES, last = SERIES + ["best K", "best K+Gap"], "best K+Gap"
    f = lambda x, y: "—" if x != x or y != y else f"{x / y:.2f}"
    jobs = sorted(df.JobID.unique().tolist())
    md = [f"# Final method sweep, same-job comparison, {ds} ({len(df):,} points, jobs {', '.join(map(str, jobs))})", "",
          "QPS at matched recall: each fixed (graph, beta, gap) ef curve interpolated in log QPS; best curve per "
          "series. u8 slots; seeds 8:4 or off (lowrec jobs). Ratios against off (no pruning, no stop) from the same "
          "jobs.", "",
          "| recall | off QPS | " + " | ".join(SERIES[1:]) + f" | {last.replace('inline16', 'i16')} / Gap |"
          + (" K (no stop / Gap) |" if len(KS) > 1 else ""), "|---" * (len(SERIES) + 2 + (len(KS) > 1)) + "|"]
    for i, r in enumerate(R):
        o = q["off"][i]
        md.append(f"| {r} | {'—' if o != o else f'{o:,.0f}'} | " + " | ".join(f(q[s][i], o) for s in SERIES[1:])
                  + f" | {f(q[last][i], q['Gap'][i])} |"
                  + (f" {q['best K K'][i]} / {q['best K+Gap K'][i]} |" if len(KS) > 1 else ""))
    h = df[(df.M == HEAD["M"]) & (df.efC == HEAD["efC"]) & (df.alpha == HEAD["alpha"]) & (df.beta == HEAD["beta"])]
    h = h[h.gap.isin([-1.0, HEAD["gap"]]) & h.seeded]
    per_ef = {}
    if len(h):
        h = h[h.JobID == h.groupby("JobID").ef.max().idxmax()]  # the job with the widest ef list
        md += ["", f"Same ef, M{HEAD['M']} efC{HEAD['efC']} alpha {HEAD['alpha']} beta {HEAD['beta']}, gap "
               f"{HEAD['gap']} (job {int(h.JobID.iloc[0])}): recall, and QPS / off QPS at that ef.", "",
               "| ef | off recall | off QPS | " + " | ".join(gs := [x for x in SERIES[1:] if not x.startswith("best")])
               + " |", "|---" * (len(gs) + 3) + "|"]
        for ef, g in h.groupby("ef"):
            row = {s: g[g.series == s].iloc[0] for s in SERIES if (g.series == s).any()}
            if "off" not in row:
                continue
            o = row["off"]
            per_ef[int(ef)] = {s: [float(v.Recall), float(v.QPS)] for s, v in row.items()}
            md.append(f"| {ef} | {o.Recall:.4f} | {o.QPS:,.0f} | " + " | ".join(
                f"{row[s].Recall:.4f}, {row[s].QPS / o.QPS:.2f}x" if s in row else "—" for s in gs) + " |")
    out = Path(a.out) if a.out else RES / "final_sweep" / f"final_sweep_{ds}{tag}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(
        {"dataset": ds, "points": len(df), "jobs": jobs, "recall": R, "qps": q, "head": HEAD, "per_ef": per_ef}, indent=1))
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
