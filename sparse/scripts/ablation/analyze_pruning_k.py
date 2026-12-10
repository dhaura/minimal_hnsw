#!/usr/bin/env python3
"""Measure dimension overlap pruning for each K, the number of top term IDs checked (run_pruning_k_perlmutter.sh).

The first table gives QPS at matched recall for each K, without a stop and with the distance-gap stop, and the ratio to
no pruning (slots, layout off). The interpolation is the same as in analyze_ladder.py: log QPS along each fixed-ef
curve, then the best curve. The second table shows what false rejects cost in recall: the recall at the same ef
(efC 200, beta 3, no stop) minus the recall without pruning.

Usage:
    module load python/3.13-26.11.0
    python analyze_pruning_k.py msmarco_full s384_rep_avg
        # reads gate_k_<ds>_s384_rep_avg/, writes gate_k_<ds>_s384_rep_avg.{md,json}
"""
import json
import sys

import pandas as pd

import analyze_ladder as lad

LAYOUTS = ["slots", "inline8", "inline16", "inline24", "inline30", "inline32"]


def speed(ds, md, out, tag=""):
    files = sorted((lad.RES / f"gate_k_{ds}{tag}").glob(f"gate_k_{ds}_*.csv"))
    if not files:
        md += [f"(no speed CSVs in gate_k_{ds}/)", ""]
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = pd.concat([df, df.Params.apply(lad.parse)], axis=1)
    df["JobID"] = df.JobID.fillna(0)  # empty outside SLURM; groupby would drop the rows
    lays = [g for g in LAYOUTS if (df.rung == g).any()]
    md[0] += f"; speed: jobs {', '.join(map(str, sorted(df.JobID.unique())))}, {len(df):,} points"
    for stop, sel, title in (("nostop", df.gap < 0, "no early stop"), ("gap", df.gap >= 0, "distance-gap stop")):
        q = {g: [lad.best(df[sel & (df.rung == g)], r) for r in lad.R] for g in lays}
        out.setdefault("qps", {})[stop] = q
        md += [f"## QPS at matched recall, {title} (ratio to no pruning)", "", "| recall | " + " | ".join(lays) + " |",
               "|---" * (len(lays) + 1) + "|"]
        for i, r in enumerate(lad.R):
            base = q["slots"][i]
            md.append(f"| {r} | " + " | ".join("—" if q[g][i] != q[g][i] else f"{q[g][i]:,.0f}" + (
                "" if g == "slots" or base != base else f" ({q[g][i] / base:.2f})") for g in lays) + " |")
        md.append("")
    h = df[(df.efC == 200) & (df.beta == 3) & (df.gap < 0)]
    md += ["## Recall at the same ef minus no pruning's (efC 200, beta 3, no stop)", "",
           "| ef | slots recall | " + " | ".join(lays[1:]) + " |", "|---" * (len(lays) + 1) + "|"]
    for ef, g in h.groupby("ef"):
        rec = {x: float(g[g.rung == x].Recall.iloc[0]) for x in lays if (g.rung == x).any()}
        if "slots" in rec:
            out.setdefault("same_ef_recall", {})[int(ef)] = rec
            md.append(f"| {ef} | {rec['slots']:.4f} | " + " | ".join(
                f"{rec[x] - rec['slots']:+.4f}" if x in rec else "—" for x in lays[1:]) + " |")
    md.append("")


def main(ds, tag=""):
    tag = f"_{tag}" if tag else ""
    md, out = [f"# Pruning K, {ds}{tag}"], {"dataset": ds}
    md.append("")
    speed(ds, md, out, tag)
    md += ["slots = no pruning (R3). inline<K>: a neighbor is scored only if one of its K heaviest term IDs",
           "(slot line 0; K = 32 can reach line 1) is in the query. Timed sweep: 5 runs per point, median.", ""]
    (lad.RES / f"gate_k_{ds}{tag}.md").write_text("\n".join(md))
    (lad.RES / f"gate_k_{ds}{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
