#!/usr/bin/env python3
"""Compare the stop rules: distance-gap stop, patience stop and no stop (ablation step B10, run_stops_perlmutter.sh).

For each family (none; gap, with the best G per recall; patience, with the best P per recall) the script reports QPS
at matched recall, interpolated as in analyze_ladder.py: log QPS along each fixed-ef curve, then the best curve over
efC, beta and the rule's parameter. It does this without dimension overlap pruning (layout off) and with it (best
over the tuned K pair), and reports the ratios to no stop, gap over patience, and the winning G and P per recall.

Usage:
    module load python/3.13-26.11.0
    python analyze_stops.py msmarco_full            # -> results/ablation/stops_<ds>.{md,json}
    python analyze_stops.py msmarco_full rep_avg    # stops_<ds>_rep_avg/ -> stops_<ds>_rep_avg.{md,json}
"""
import json
import sys

import pandas as pd

import analyze_ladder as lad


def parse(p):
    kv = dict(t.split("=", 1) for t in p.split())
    return pd.Series(dict(layout=kv.get("layout", "off"), efC=int(kv["efC"]), beta=int(kv["beta"]), ef=int(kv["ef"]),
                          gap=float(kv.get("gap", -1.0)), pat=int(kv.get("pat", 0))))


def best(df, r):
    """(QPS, parameter) of the best curve at recall r; curves = (job, layout, efC, beta, gap, pat)."""
    out = (float("nan"), "")
    for key, c in df.groupby(["JobID", "layout", "efC", "beta", "gap", "pat"]):
        q = lad.at_recall(c.sort_values("ef"), r)
        if q == q and not q <= out[0]:
            gap, pat = key[4], key[5]
            out = (q, f"g{gap:g}" if gap >= 0 else (f"P{pat}" if pat > 0 else "-"))
    return out


def main(ds, tag=""):
    name = f"stops_{ds}_{tag}" if tag else f"stops_{ds}"
    d = lad.RES / name
    files = sorted(d.glob(f"stops_{ds}_*.csv"))
    if not files:
        sys.exit(f"no stop CSVs in {d}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = pd.concat([df, df.Params.apply(parse)], axis=1)
    df["JobID"] = df.JobID.fillna(0)
    fam = {"none": (df.gap < 0) & (df.pat == 0), "gap": (df.gap >= 0) & (df.pat == 0),
           "patience": (df.pat > 0) & (df.gap < 0)}  # exclusive: a row with both is a combined rule
    prune = {"no gate": df.layout == "off", "gate (tuned K)": df.layout != "off"}  # keys: JSON names fig_stops reads
    md = [f"# Stop rules, {ds} (jobs {', '.join(map(str, sorted(df.JobID.unique())))}, {len(df):,} points)", ""]
    out = {"dataset": ds, "recall": lad.R}
    f2 = lambda x, y: "—" if x != x or y != y or not y else f"{x / y:.2f}"
    for gname, gsel in prune.items():
        res = {k: [best(df[gsel & s], r) for r in lad.R] for k, s in fam.items()}
        out[gname] = {k: [[q, p] for q, p in v] for k, v in res.items()}
        md += [f"## QPS at matched recall, {gname.replace('gate', 'pruning')}", "",
               "| recall | none | gap (best G) | patience (best P) | gap / none | patience / none | gap / patience |",
               "|---|---|---|---|---|---|---|"]
        for i, r in enumerate(lad.R):
            (qn, _), (qg, pg), (qp, pp) = res["none"][i], res["gap"][i], res["patience"][i]
            cell = lambda q, p="": "—" if q != q else f"{q:,.0f}" + (f" ({p})" if p else "")
            md.append(f"| {r} | {cell(qn)} | {cell(qg, pg)} | {cell(qp, pp)} | {f2(qg, qn)} | {f2(qp, qn)} | "
                      f"{f2(qg, qp)} |")
        md.append("")
    md += ["Each stop family takes its best parameter per recall (G in 0.05-0.3, P in 32-512); \"—\" = recall not",
           "reached. Same graph, node and pruning setting for every family (one job per dataset, one graph per efC)."]
    (lad.RES / f"{name}.md").write_text("\n".join(md) + "\n")
    (lad.RES / f"{name}.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
