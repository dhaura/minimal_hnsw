#!/usr/bin/env python3
"""Plot what fixed-size slots buy, against slot size (256-512 B).

Panel (a) is the speedup of u8 rows in fixed-size slots (no dimension overlap pruning) over the same rows packed back
to back (SD-QC), at recall 0.98 with the distance-gap stop. Panel (b) is the slot memory, the slots plus the overflow
blob.

The data is results/ablation/slot_size_<ds>_packed_rep_avg.json (from analyze_slot_size.py), the mean of three
independent jobs per efC. Each job builds one graph and searches it
with packed rows and with slots of every size (LAYOUT_SET=packed_off), so all layouts share the graph and the node and
return the same results. It also writes fig_slot_size.tsv.

Usage:
    module load python/3.13-26.11.0
    python fig_slot_size.py    # -> results/figures/fig_slot_size/ and fig_slot_size.tsv
"""
import json

import pandas as pd

from paper_style import BLACK, DATASET, KNAME, OUT, line, panels, save_panels

SRC = OUT.parent / "ablation"
R = [0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995]  # analyze_ladder.R
RECALL = 0.98


def main():
    fig, (a, b) = panels(1, 2)
    rows = []
    for ds in DATASET:
        d = json.load(open(SRC / f"slot_size_{ds}_packed_rep_avg.json"))
        sizes, q = d["sizes"], d["qps"]["gap"]
        i = R.index(RECALL)
        rel = [q[f"off@{s}"][i] / q["packed"][i] for s in sizes]
        gib = [d["memory"][str(s)][1] / 1024 for s in sizes]
        line(a, sizes, rel, ds)
        line(b, sizes, gib, ds)
        rows += [dict(dataset=ds, slot_bytes=s, qps_rel_packed=r, memory_gib=g, overflow_rows=d["memory"][str(s)][0])
                 for s, r, g in zip(sizes, rel, gib)]
    a.axhline(1.0, color=BLACK, lw=0.6)
    a.set_ylabel(f"Speedup over {KNAME['packed']}")
    b.set_ylabel("Memory (GiB)")
    b.set_ylim(0, None)
    for ax in (a, b):
        ax.set_xticks([256, 320, 384, 448, 512], ["256", "", "384", "", "512"])  # every other label fits
        ax.set_xlim(240, 528)
        ax.set_xlabel("Slot size (B)")
    save_panels(fig, (a, b), "fig_slot_size", ["qps", "memory"], legend=(*a.get_legend_handles_labels(), 2))
    pd.DataFrame(rows).to_csv(OUT / "fig_slot_size.tsv", sep="\t", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
