#!/usr/bin/env python3
"""Average repeated sweep jobs point by point, so the analysis sees one mean curve instead of the best of several.

It reads every <prefix>_M32_efc<E>_a0.85_<jobid>.csv in <folder>; each is an independent job (its own node and graph
build, the same grid). It writes <folder>_avg/<prefix>_M32_efc<E>_a0.85_avg.csv with one row per (efC, Model,
Params): the mean Recall and RR@10, the geometric mean QPS (SearchSecMedian and AmortizedUsPerQuery recomputed from
it), the mean IndexSec, JobID "avg" and Host "avg<number of jobs>". A point missing from any job is dropped, and jobs
are counted per efC, since a runner may run one efC per job.

It also writes <folder>_job<i>/ for i = 1..n, with symlinks to the i-th job of each efC by job id (.log files
included), so the analysis can run on each replicate to show the spread. _avg/ links the first job's .log files,
since slot overflow and memory depend only on the data. It prints the per-point spread of QPS and recall across jobs,
and it will not overwrite an existing output folder.

Usage:
    module load python/3.13-26.11.0
    python average_runs.py ../results/ablation/stops_msmarco_full_rep
    python analyze_stops.py msmarco_full rep_avg      # then rep_job<i> for each replicate
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src = Path(sys.argv[1]).resolve()
pat = re.compile(r"^(.*_M32_efc(\d+)_a0\.85)_(\d+)\.(csv|log)$")
every = [(f, pat.match(f.name)) for f in sorted(src.iterdir())]
every = [(f, m) for f, m in every if m]
files = [(f, m) for f, m in every if m.group(4) == "csv"]
per = {}  # stem -> its job ids, sorted
for _, m in files:
    per.setdefault(m.group(1), set()).add(m.group(3))
per = {k: sorted(v, key=int) for k, v in per.items()}
counts = {len(v) for v in per.values()}
if len(counts) != 1 or min(counts) < 2:
    sys.exit(f"need the same number (>= 2) of jobs per efC in {src}: {per}")
n_rep = counts.pop()
outs = [Path(f"{src}_avg")] + [Path(f"{src}_job{i}") for i in range(1, n_rep + 1)]
for o in outs:
    if o.exists():
        sys.exit(f"refusing to overwrite {o}")
    o.mkdir()
for f, m in every:  # replicate folders: symlinks, no copies
    i = per[m.group(1)].index(m.group(3)) + 1
    (Path(f"{src}_job{i}") / f.name).symlink_to(f)
    if i == 1 and m.group(4) == "log":
        (Path(f"{src}_avg") / f.name.replace(f"_{m.group(3)}.log", "_avg.log")).symlink_to(f)

for stem in sorted({m.group(1) for _, m in files}):
    parts = [pd.read_csv(f) for f, m in files if m.group(1) == stem]
    jobs = per[stem]
    cols = list(parts[0].columns)
    df = pd.concat(parts, ignore_index=True)
    g = df.groupby(["Model", "Params"], sort=False)
    n = g.JobID.nunique()
    keep = n[n == len(jobs)].index
    first = g.first().loc[keep]
    out = first.copy()
    out["Recall"] = g.Recall.mean().loc[keep]
    out["RR@10"] = g["RR@10"].mean().loc[keep]
    out["IndexSec"] = g.IndexSec.mean().loc[keep]
    out["QPS"] = g.QPS.apply(lambda v: float(np.exp(np.log(v).mean()))).loc[keep]
    out["SearchSecMedian"] = first.NumQueries / out.QPS
    out["AmortizedUsPerQuery"] = 1e6 / out.QPS
    out["SearchSecRuns"] = ""
    out["JobID"], out["Host"] = "avg", f"avg{len(jobs)}"
    out = out.reset_index()[cols]
    out.to_csv(Path(f"{src}_avg") / f"{stem}_avg.csv", index=False)
    cv = (g.QPS.std() / g.QPS.mean()).loc[keep]
    dr = (g.Recall.max() - g.Recall.min()).loc[keep]
    print(f"{stem}: {len(out)} points ({len(n) - len(keep)} dropped), jobs {jobs}; QPS CV across jobs median "
          f"{cv.median():.3f} p95 {cv.quantile(0.95):.3f} max {cv.max():.3f}; recall range median {dr.median():.4f} "
          f"max {dr.max():.4f}")
print("wrote", ", ".join(o.name for o in outs))
