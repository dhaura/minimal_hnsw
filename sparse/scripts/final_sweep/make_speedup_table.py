#!/usr/bin/env python3
"""Build the speedup table (speedup_vs_baselines.csv) from a Pareto CSV.

For each recall threshold r, it takes every method's best QPS among its points with recall >= r, and COGS's ratio
to each baseline (--ours: COGS's Model name in the CSV). The columns are recall,ours_qps,<B>_qps,vs_<B>,...,
as in the original table. make_final_figures.sh runs it on the pareto_*.csv files that merge_results.py writes.

Usage:
    python3 make_speedup_table.py <pareto.csv> <out.csv> [--thresholds 0.90,...,0.99]
                                  [--ours SparseHNSW] [--baselines SEISMIC,kANNolo,...]
"""
import argparse
import csv

OURS = "SparseHNSW"
BASELINES = ["SEISMIC", "kANNolo", "PyANNS", "GrassRMA", "SINDI"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pareto")
    ap.add_argument("out")
    ap.add_argument("--thresholds", default="0.90,0.91,0.92,0.93,0.94,0.95,0.96,0.97,0.98,0.99")
    ap.add_argument("--ours", default=OURS, help="model whose speedup is reported")
    ap.add_argument("--baselines", default=",".join(BASELINES), help="comma list of models to compare against")
    args = ap.parse_args()
    ours_model, baselines = args.ours, args.baselines.split(",")
    rows = list(csv.DictReader(open(args.pareto)))

    def best(model, r):
        q = [float(x["QPS"]) for x in rows if x["Model"] == model and float(x["Recall"]) >= r]
        return max(q) if q else None

    header = ["recall", "ours_qps"]
    for b in baselines:
        header += [f"{b}_qps", f"vs_{b}"]
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for t in [float(x) for x in args.thresholds.split(",")]:
            ours = best(ours_model, t)
            line = [f"{t:g}", round(ours) if ours else ""]
            for b in baselines:
                q = best(b, t)
                line += [round(q) if q else "", round(ours / q, 2) if ours and q else ""]
            w.writerow(line)
    print(open(args.out).read())


if __name__ == "__main__":
    main()
