#!/usr/bin/env python3
"""Make the table of incremental speedups along the ablation ladder (the steps of fig_ladder_curves).

Each step's QPS is divided by the previous step's at matched recall, and the table also gives the cumulative speedup
over SS-HC. The data and interpolation are those of fig_ladder_curves: the same-job ladder CSVs at 384 B, the best
fixed-ef curve over efC and beta, log-QPS interpolation, and dimension overlap pruning as the best over the tuned K
pair. Steps R0-R4 run without an early stop, as in the figure; R5 is R4 plus the distance-gap stop (the best gap per
point), which the figure does not draw.

Usage:
    module load python/3.13-26.11.0
    python tab_ladder_steps.py    # -> results/figures/tab_ladder_steps.{tsv,tex}
"""
import pandas as pd

from fig_ladder_curves import LADDER, RUNGS, lad
from paper_style import DATASET, KNAME, OUT

RECALLS = [0.92, 0.95, 0.98, 0.99]
STEPS = [(code, KNAME[key], lays, False) for code, key, lays in RUNGS] + [("R5", "+ gap stop", RUNGS[-1][2], True)]


def load_all(ds):
    files = sorted((lad.RES / LADDER[ds]).glob(f"ladder_{ds}_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = pd.concat([df, df.Params.apply(lad.parse)], axis=1)
    df["JobID"] = df.JobID.fillna(0)
    return df


def main():
    rows = []
    for ds in DATASET:
        df = load_all(ds)
        prev = base = None
        for code, name, lays, stop in STEPS:
            sub = df[df.rung.isin(lays) & ((df.gap >= 0) if stop else (df.gap < 0))]
            floor = sub.Recall.min()
            q = [lad.best(sub, r) for r in RECALLS]
            base = base or q
            for i, r in enumerate(RECALLS):
                rows.append(dict(dataset=ds, step=code, kernel=name, recall=r, qps=q[i], below_floor=r < floor,
                                 vs_previous=q[i] / prev[i] if prev else float("nan"), vs_merge=q[i] / base[i]))
            prev = q
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "tab_ladder_steps.tsv", sep="\t", index=False, float_format="%.4f")

    cols = " & ".join(f"{r:.2f}" for r in RECALLS)
    L = [r"\begin{tabular}{l" + "r" * 2 * len(RECALLS) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{{len(RECALLS)}}}{{c}}{{{DATASET[d]['label']}}}" for d in DATASET) + r" \\",
         r"Recall@10 & " + cols + " & " + cols + r" \\", r"\midrule"]
    for code, name, _, _ in STEPS:
        cells = []
        for ds in DATASET:
            for _, x in t[(t.dataset == ds) & (t.step == code)].iterrows():
                c = "--" if code == "R0" else f"{x.vs_previous:.2f}$\\times$"
                cells.append(c + (r"$^\dagger$" if x.below_floor else ""))
        L.append(f"{name} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          "% Speedup of each step over the previous step at matched recall (64 threads); R0-R4 no early stop,",
          "% last row = gap stop added to SD-QF-P. dagger: below the step's lowest reached recall."]
    (OUT / "tab_ladder_steps.tex").write_text("\n".join(L) + "\n")

    for ds in DATASET:
        print(f"\n{ds}: step over previous (cumulative over SS-HC)")
        p = t[t.dataset == ds].pivot(index="step", columns="recall")
        for code, name, _, _ in STEPS:
            print(f"  {name:12s}", "  ".join(f"{p.loc[code, ('vs_previous', r)]:5.2f} ({p.loc[code, ('vs_merge', r)]:4.2f})"
                                          + ("*" if p.loc[code, ("below_floor", r)] else " ") for r in RECALLS))


if __name__ == "__main__":
    main()
