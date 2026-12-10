#!/usr/bin/env python3
"""Compare slot sizes (ablation step B4, run_slot_size_perlmutter.sh).

The script reports three things:
  1. Overflow rows and slot memory for each size, from the binary's "Slot layout ..." lines in the .log next to each
     CSV.
  2. QPS at matched recall for each size, without and with dimension overlap pruning (tuned K: the best curve over K,
     as over beta), each without a stop and with the distance-gap stop. Ratios are to the default size when the study
     ran (320 B on msmarco_full, 448 B on nq_splade). The interpolation is as in analyze_ladder.py. When the job also
     ran the baseline without slots (LAYOUT_SET=packed_off, where layout "packed" means packed u8 rows, SD-QC), it
     also reports slots without pruning over packed.
  3. A check that every size gives the same recall at the same (efC, beta, gap, K, ef), since only the stride changes.

Usage:
    module load python/3.13-26.11.0
    python analyze_slot_size.py msmarco_full            # -> results/ablation/slot_size_<ds>.{md,json}
    python analyze_slot_size.py msmarco_full rep_avg    # slot_size_<ds>_rep_avg/ -> slot_size_<ds>_rep_avg.*
"""
import json
import re
import sys

import pandas as pd

import analyze_ladder as lad

DEFAULT = {"msmarco_full": 320, "nq_splade": 448}


def main(ds, tag=""):
    name = f"slot_size_{ds}_{tag}" if tag else f"slot_size_{ds}"
    d = lad.RES / name
    files = sorted(d.glob(f"slot_size_{ds}_*.csv"))
    if not files:
        sys.exit(f"no slot-size CSVs in {d}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = pd.concat([df, df.Params.apply(lad.parse)], axis=1)  # rung = full layout, e.g. inline8@384
    df["JobID"] = df.JobID.fillna(0)
    df["size"] = pd.to_numeric(df.rung.str.split("@").str[1]).fillna(0).astype(int)  # packed: no slots, size 0
    df["lay"] = df.rung.str.split("@").str[0]  # layout without the size
    has_packed = (df.lay == "packed").any()
    sizes = sorted(s for s in df["size"].unique() if s > 0)
    ks = sorted({g for g in df.lay if g not in ("off", "packed")}, key=lambda g: int(g[6:]))
    ref = DEFAULT[ds]
    md = [f"# Slot size, {ds} ({len(df):,} points, jobs {', '.join((j if isinstance(j, str) else str(int(j))) for j in sorted(df.JobID.unique()))}, "
          f"pruning K {', '.join(k[6:] for k in ks)})", ""]
    out = {"dataset": ds, "sizes": [int(s) for s in sizes]}

    mem = {}
    for f in sorted(d.glob(f"slot_size_{ds}_*.log")):
        for m in re.finditer(r"Slot layout off@(\d+): slot_size=\d+ B, overflow rows=(\d+), ([\d.]+) MiB", f.read_text()):
            mem[int(m.group(1))] = (int(m.group(2)), float(m.group(3)))
    rows = {"msmarco_full": 8841823, "nq_splade": 2680893}.get(ds)
    md += ["## Overflow and memory", "", "| slot B | overflow rows | share | slot memory GiB |", "|---|---|---|---|"]
    for s in sizes:
        o, mib = mem.get(int(s), (None, None))
        share = f"{o / rows:.2%}" if o is not None and rows else "—"
        md.append(f"| {s} | {o:,} | {share} | {mib / 1024:.2f} |" if o is not None else f"| {s} | — | — | — |")
    out["memory"] = {int(s): mem.get(int(s)) for s in sizes}
    md.append("")

    for stop, sel, title in (("nostop", df.gap < 0, "no early stop"), ("gap", df.gap >= 0, "distance-gap stop")):
        q = {}
        for s in sizes:
            at = sel & (df["size"] == s)
            q[f"off@{s}"] = [lad.best(df[at & (df.lay == "off")], r) for r in lad.R]
            q[f"gate@{s}"] = [lad.best(df[at & ~df.lay.isin(["off", "packed"])], r) for r in lad.R]
        if has_packed:
            q["packed"] = [lad.best(df[sel & (df.lay == "packed")], r) for r in lad.R]
        out.setdefault("qps", {})[stop] = q
        cols = [f"{g}@{s}" for g in (("off", "gate") if ks else ("off",)) for s in sizes]
        md += [f"## QPS at matched recall, {title} (ratio to {ref} B with the same pruning setting)", "",
               "| recall | " + " | ".join(c.replace("gate", "tuned K") for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for i, r in enumerate(lad.R):
            cell = []
            for c in cols:
                v, b = q[c][i], q[f"{c.split('@')[0]}@{ref}"][i]
                cell.append("—" if v != v else f"{v:,.0f}" + ("" if c.endswith(f"@{ref}") or b != b else f" ({v / b:.2f})"))
            md.append(f"| {r} | " + " | ".join(cell) + " |")
        md.append("")
        if has_packed:
            md += [f"## Slots without pruning over no slots (packed u8 rows), {title}", "",
                   "| recall | packed QPS | " + " | ".join(f"off@{s}" for s in sizes) + " |", "|---" * (len(sizes) + 2) + "|"]
            for i, r in enumerate(lad.R):
                p = q["packed"][i]
                md.append(f"| {r} | " + ("—" if p != p else f"{p:,.0f}") + " | " + " | ".join(
                    "—" if q[f"off@{s}"][i] != q[f"off@{s}"][i] or p != p else f"{q[f'off@{s}'][i] / p:.2f}"
                    for s in sizes) + " |")
            md.append("")

    key = ["efC", "beta", "gap", "lay", "ef"]
    spread = df.groupby(key).Recall.agg(lambda x: x.max() - x.min())
    md += [f"Same-prediction check: max recall spread across sizes at equal (efC, beta, gap, K, ef) = {spread.max():.2e} "
           f"over {len(spread):,} points (0 expected).", "",
           "off@B = no pruning, slots of B bytes; tuned K@B = best pruned curve over K at that size. Rows longer",
           "than B live in the overflow blob (slot line 0 then holds a pointer, so the pruning check of such a row",
           "also reads the blob). Timed sweep, 5 runs, median.", ""]
    out["max_recall_spread"] = float(spread.max())
    if has_packed:  # packed and slots hold the same u8 codes in the same order: same predictions expected
        k4 = ["efC", "beta", "gap", "ef"]
        pk = df[df.lay == "packed"].set_index(k4).Recall
        dv = (df[df.lay == "off"].set_index(k4).Recall - pk).abs()
        md.insert(-5, f"Packed vs slots check: max |recall(packed) - recall(off@B)| at equal (efC, beta, gap, ef) = "
                      f"{dv.max():.2e} over {dv.notna().sum():,} pairs (0 expected).")
        out["max_recall_diff_packed"] = float(dv.max())
    (lad.RES / f"{name}.md").write_text("\n".join(md))
    (lad.RES / f"{name}.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
