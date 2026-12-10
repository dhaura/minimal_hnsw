#!/usr/bin/env python3
"""Summarize the kernel microbenchmark (bench_distance, run by run_kernel_bench_perlmutter.sh on one pinned core).

The first table uses the whole base and the best of 3 repetitions. It gives ns per call and GB/s for each kernel and
the ratios between steps: merge / dense-fp16 is what the dense query buys, dense-fp16 / packed what u8 rows buy, and
packed / slots what fixed slots buy. It also gives the memory share of dense-fp16, (dense-fp16 - floor-alu) /
dense-fp16, and compares the pruning check alone (gate<K>) with the check plus slots (inline<K>). Random rows pass
the check far less often than real neighbors do (the log prints the pass rate), so inline<K> here is a lower bound on
its cost inside the search; fig_time_split measures that.

The second table follows ns per call as the random rows spread from an L2-sized working set to the whole base. The
hardware counters (section 3 of the log) stay in the log.

Usage:
    module load python/3.13-26.11.0
    python analyze_kernel_bench.py msmarco_full s384   # kernel_bench_<ds>_s384/ -> kernel_bench_<ds>_s384.{md,json}
"""
import json
import re
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results" / "ablation"
LINE = re.compile(r"^(\S+)\s+([\d.]+) ns/call\s+([\d.]+) GB/s")


def parse(path):
    sweep, full, passes, sec, ws = {}, {}, {}, 0, None
    for line in path.read_text().splitlines():
        m = re.match(r"#+ (\d)\.", line)
        if m:
            sec = int(m.group(1))
            continue
        m = re.match(r"working set: (\d+) rows = ([\d.]+) MB", line)
        if m:
            ws = (int(m.group(1)), float(m.group(2)))
            continue
        m = re.match(r"^(gate\d+)\s+pass rate ([\d.]+)%", line)
        if m:
            passes[m.group(1)] = float(m.group(2)) / 100
            continue
        m = LINE.match(line)
        if m and sec in (1, 2):
            k, ns, gbs = m.group(1), float(m.group(2)), float(m.group(3))
            d = sweep.setdefault(ws, {}) if sec == 1 else full
            if k not in d or ns < d[k][0]:  # best rep
                d[k] = (ns, gbs)
    return sweep, full, passes


def main(ds, tag=""):
    stem = f"kernel_bench_{ds}" + (f"_{tag}" if tag else "")  # tag s384: SLOT_SIZE=384 run
    logs = sorted((RES / stem).glob(f"kernel_bench_{ds}_*.log"))
    if not logs:
        sys.exit(f"no kernel-bench logs in {RES / stem}")
    sweep, full, passes = parse(logs[-1])
    md = [f"# Kernel microbenchmark, {ds} ({logs[-1].name}; one core, local memory, alpha 0.85)", "",
          "## Whole base, best of 3 reps", "", "| kernel | ns/call | GB/s |", "|---|---|---|"]
    md += [f"| {k} | {ns:.1f} | {gbs:.2f} |" for k, (ns, gbs) in full.items()]
    ns = lambda k: full[k][0] if k in full else float("nan")
    r = lambda a, b: f"{ns(a) / ns(b):.2f}" if a in full and b in full else "—"
    md += ["", "| read-out | value |", "|---|---|",
           f"| merge / dense-fp16 (dense query) | {r('merge', 'dense-fp16')} |",
           f"| dense-fp16 / packed (u8 rows) | {r('dense-fp16', 'packed')} |",
           f"| packed / slots (fixed slots) | {r('packed', 'slots')} |",
           f"| merge / slots (R0 -> R3 per call) | {r('merge', 'slots')} |",
           f"| dense-fp16 memory share | {(ns('dense-fp16') - ns('floor-alu')) / ns('dense-fp16'):.0%} |",
           f"| dense-fp16 fusion penalty ns (> 0: loads and ALU do not overlap) | "
           f"{ns('dense-fp16') - ns('floor-alu') - ns('floor-mem'):.1f} |"]
    for g in sorted((k for k in full if k.startswith("gate")), key=lambda k: int(k[4:])):
        kk = "inline" + g[4:]
        md.append(f"| {kk}: check {ns(g):.1f} ns, random-row pass {passes.get(g, float('nan')):.1%}, "
                  f"measured {ns(kk):.1f} ns | |")
    kern = [k for k in ("floor-alu", "floor-mem", "merge", "dense-fp16", "dense-fp16-pf", "packed", "slots")
            if any(k in v for v in sweep.values())] + sorted({k for v in sweep.values() for k in v if k[0] in "gi"},
                         key=lambda k: (k[0] != "g", int(re.sub(r"\D", "", k))))
    md += ["", "## Working-set sweep (ns/call, one rep)", "", "| rows | MB (fp32 pairs) | " + " | ".join(kern) + " |",
           "|---" * (len(kern) + 2) + "|"]
    for (n, mb), v in sorted(sweep.items()):
        md.append(f"| {n:,} | {mb:,.1f} | " + " | ".join(f"{v[k][0]:.1f}" if k in v else "—" for k in kern) + " |")
    md += ["", "Random rows, 32 per batch as a neighbor list; floor-alu reads 16 L1-resident rows, floor-mem reads the rows",
           "without arithmetic. GB/s counts row payload bytes (gate<K>: one 64 B line per call; inline<K>: + rows that pass).", ""]
    (RES / f"{stem}.md").write_text("\n".join(md))
    (RES / f"{stem}.json").write_text(json.dumps({"dataset": ds, "log": logs[-1].name, "full": full,
        "sweep": {str(k[0]): v for k, v in sweep.items()}, "pass_random": passes}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
