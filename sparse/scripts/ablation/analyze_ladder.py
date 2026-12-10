#!/usr/bin/env python3
"""Show what each contribution buys, using the ablation ladder (run_ladder_perlmutter.sh; same jobs, same graphs).

Each rung adds one feature to the one before:
  R0 merge       fp16 rows scored by the sorted-list merge
  R1 dense-fp16  + the dense query
  R2 packed      + u8 rows
  R3 slots       + fixed slots (layout off in the CSV)
  R4 inline16    + dimension overlap pruning

The script writes three tables:
  1. QPS at matched recall per rung, without a stop and with the distance-gap stop (best gap). Each fixed (graph, beta,
     gap) ef curve is interpolated linearly in log QPS at the target recall, and a rung's QPS is its best curve. Step
     ratios R1/R0 .. R4/R3 and R4/R0. The grid bottoms out near recall 0.915 (seeds, and ef <= k*beta is a single
     point), so the table starts at 0.92.
  2. Recall and QPS per rung at the same ef (efC 200, beta 3, no stop). R0 and R1 should match in recall (the same
     arithmetic up to fp32 summation order), and so should R2 and R3 (the same u8 codes).
  3. IndexSec per rung: graph + seeds for merge and dense-fp16, plus the u8 build for packed and slots, plus the
     top-16-first slot rebuild for inline16.

Usage:
    module load python/3.13-26.11.0
    python analyze_ladder.py msmarco_full          # -> results/ablation/ladder_<ds>.{md,json}
    python analyze_ladder.py msmarco_full k8-16
        # tuned K (OVERLAP_KS runs): reads ladder_<ds>_k8-16/, writes ladder_<ds>_k8-16.{md,json}
With tuned K, R4 is the best curve over the inline<K> layouts (as over beta), and the same-ef table gets one R4
column per K.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

R = [0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995]
RES = Path(__file__).resolve().parent.parent / "results" / "ablation"
RUNGS = [("R0", "merge"), ("R1", "dense-fp16"), ("R2", "packed"), ("R3", "slots"), ("R4", "inline16")]


def parse(p):
    kv = dict(t.split("=", 1) for t in p.split())
    return pd.Series(dict(rung=kv.get("layout", "slots"), efC=int(kv["efC"]), beta=int(kv["beta"]),
                          ef=int(kv["ef"]), gap=float(kv.get("gap", -1.0))))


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


def best(df, r):
    v = [at_recall(c.sort_values("ef"), r) for _, c in df.groupby(["JobID", "rung", "efC", "beta", "gap"])]
    v = [x for x in v if x == x]
    return max(v) if v else float("nan")


def main(ds, tag=""):
    name = f"ladder_{ds}" + (f"_{tag}" if tag else "")
    files = sorted((RES / name).glob(f"ladder_{ds}_*.csv"))
    if not files:
        sys.exit(f"no ladder CSVs in {RES / name}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = pd.concat([df, df.Params.apply(parse)], axis=1)
    ks = sorted(df.rung[df.rung.str.startswith("inline")].unique(), key=lambda g: int(g[6:]))
    # R4 with tag = best curve over every K (matched-recall tables); per-K R4 columns in the other tables
    rungs = RUNGS[:4] + [("R4", "tuned")] if tag else RUNGS
    cols = RUNGS[:4] + [("R4", k) for k in ks] if tag else RUNGS
    f = lambda x, y: "—" if x != x or y != y or not y else f"{x / y:.2f}"
    q = {}
    for stop, sel in (("nostop", df.gap < 0), ("gap", df.gap >= 0)):
        q[stop] = {n: [best(df[sel & (df.rung.isin(ks) if n == "tuned" else df.rung == n)], r) for r in R]
                   for _, n in rungs}
        for k in ks if tag else []:
            q[stop][k] = [best(df[sel & (df.rung == k)], r) for r in R]
    jobs = sorted(df.JobID.unique().tolist())
    md = [f"# Ablation ladder, {ds} ({len(df):,} points, jobs {', '.join(map(str, jobs))}, efC {sorted(int(x) for x in df.efC.unique())}, lowest recall {df.Recall.min():.4f})", ""]
    for stop, title in (("nostop", "no early stop"), ("gap", "distance-gap stop (best gap per point)")):
        Q = q[stop]
        md += [f"## QPS at matched recall, {title}", "",
               "| recall | " + " | ".join(f"{k} {n} QPS" for k, n in rungs) + " | R1/R0 | R2/R1 | R3/R2 | R4/R3 | R4/R0 |"
               + "".join(f" {k}/R3 |" for k in ks if tag), "|---" * (len(rungs) + 6 + len(ks if tag else [])) + "|"]
        for i, r in enumerate(R):
            v = [Q[n][i] for _, n in rungs]
            md.append(f"| {r} | " + " | ".join("—" if x != x else f"{x:,.0f}" for x in v) + " | "
                      + " | ".join(f(v[j + 1], v[j]) for j in range(4)) + f" | {f(v[4], v[0])} |"
                      + "".join(f" {f(Q[k][i], v[3])} |" for k in ks if tag))
        md.append("")
    h = df[(df.efC == 200) & (df.beta == 3) & (df.gap < 0)]
    per_ef = {}
    if len(h):
        md += ["## Same ef, efC 200, beta 3, no stop: recall, and QPS / R0 QPS", "",
               "| ef | " + " | ".join(f"{k} {n}" for k, n in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for ef, g in h.groupby("ef"):
            row = {n: g[g.rung == n].iloc[0] for _, n in cols if (g.rung == n).any()}
            if "merge" not in row:
                continue
            per_ef[int(ef)] = {n: [float(v.Recall), float(v.QPS)] for n, v in row.items()}
            md.append(f"| {ef} | " + " | ".join(f"{row[n].Recall:.4f}, {row[n].QPS / row['merge'].QPS:.2f}x" if n in row else "—"
                                                for _, n in cols) + " |")
        md.append("")
    idx = df.groupby(["efC", "rung"]).IndexSec.median().unstack()
    md += ["## IndexSec per rung (median over the job's rows)", "",
           "| efC | " + " | ".join(n for _, n in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for efc, r in idx.iterrows():
        md.append(f"| {efc} | " + " | ".join(f"{r[n]:.0f}" if n in r and r[n] == r[n] else "—" for _, n in cols) + " |")
    out = RES / name
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"dataset": ds, "jobs": jobs, "recall": R, "qps": q,
                                                    "per_ef": per_ef, "index_sec": idx.to_dict()}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
