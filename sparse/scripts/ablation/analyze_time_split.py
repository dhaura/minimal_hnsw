#!/usr/bin/env python3
"""Show where the search time goes on each ablation rung (ablation step C1, run_time_split_perlmutter.sh).

It reads the sparse_profile logs, which hold one block per "PROF rung=<name> ef=<ef>" with batch passes and replay@64
/ replay@1 inside. On the efC 200 graph, a rung's smaller ef is its recall-0.95 point and the larger one its 0.98
point; the efC 1600 graph holds the 0.99 point. For every target, rung and thread setting, the script reports the
time per query in thread-microseconds (wall time x threads / queries), split into the distance kernel, the pruning
check and the traversal; the ns per distance call (kernel time only); and the replay validity flags.

Usage:
    module load python/3.13-26.11.0
    python analyze_time_split.py msmarco_full            # -> results/ablation/time_split_<ds>.{md,json}
    python analyze_time_split.py msmarco_full tunedk     # time_split_<ds>_tunedk/: slots + best-K pruning as R4
"""
import json
import re
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results" / "ablation"
RUNGS = [("R0", "merge"), ("R1", "dense-fp16"), ("R2", "packed"), ("R3", "slots"), ("R4", "inline16")]


def parse(path):
    pts, cur, mode = [], None, None
    for line in path.read_text().splitlines():
        m = re.match(r"PROF rung=(\S+) ef=(\d+)", line)
        if m:
            cur = {"rung": m.group(1), "ef": int(m.group(2))}
            pts.append(cur)
            continue
        m = re.match(r"PROF mode=(\w+) search_threads=(\d+) nq=(\d+)", line)
        if m and cur is not None:
            mode = f"{m.group(1)}@{m.group(2)}"
            cur.setdefault(mode, {})["nq"] = int(m.group(3))
            cur[mode]["threads"] = int(m.group(2))
            continue
        if cur is None or mode is None or not line.startswith("PROF "):
            continue
        for k, v in re.findall(r"(\w+)=([-0-9.e+]+)", line):
            cur[mode][k] = float(v)  # the second batch pass overwrites the warm-up
    return pts


def row(code, name, p, mode):
    r = p.get(mode)
    if not r or "full_s" not in r:
        return f"| {code} {name} | {p['ef']} | missing |" + " |" * 8, None
    us = 1e6 * r["threads"] / r["nq"]
    v = {"ef": p["ef"], "recall": p.get(f"batch@{p['batch_t']}", {}).get("recall", float("nan")) / 100,
         "qps": p.get(f"batch@{p['batch_t']}", {}).get("qps", float("nan")), "total_us": r["full_s"] * us,
         "dist_us": r["distance_s"] * us, "gate_us": r["gate_s"] * us, "trav_us": r["traversal_s"] * us,
         "ns_call": r["distance_s"] * r["threads"] * 1e9 / r["ndist"], "ok": int(r["ndist_match"]) and int(r["gate_replay_ndist_match"])}
    return (f"| {code} {name} | {v['ef']} | {v['recall']:.4f} | {v['qps']:,.0f} | {v['total_us']:.0f} | {v['dist_us']:.0f} "
            f"({v['dist_us'] / v['total_us']:.0%}) | {v['gate_us']:.0f} | {v['trav_us']:.0f} ({v['trav_us'] / v['total_us']:.0%}) | "
            f"{v['ns_call']:.0f} | {'yes' if v['ok'] else 'NO'} |"), v


def main(ds, tag=""):
    stem = f"time_split_{ds}" + (f"_{tag}" if tag else "")
    d = RES / stem
    logs = {int(re.search(r"_efc(\d+)_", f.name).group(1)): f for f in sorted(d.glob(f"time_split_{ds}_*.log"))}
    if not logs:
        sys.exit(f"no time-split logs in {d}")
    targets = []
    for efc, f in sorted(logs.items()):
        pts = parse(f)
        for p in pts:
            p["batch_t"] = max((v["threads"] for k, v in p.items() if k.startswith("batch@")), default=0)
        for name in {p["rung"] for p in pts}:
            mine = sorted((p for p in pts if p["rung"] == name), key=lambda p: p["ef"])
            for p, r in zip(mine, [0.95, 0.98] if efc == 200 else [0.99]):
                p["target"] = r
        targets += [(r, efc, [p for p in pts if p.get("target") == r]) for r in ([0.95, 0.98] if efc == 200 else [0.99])]
    pruned = sorted({p["rung"] for _, _, ps in targets for p in ps if p["rung"].startswith("inline")})
    rungs = RUNGS[:4] + [("R4", g) for g in pruned]  # the pruning rung(s) found in the logs
    out, md = {}, [f"# Time split per rung, {ds} ({', '.join(f.name for f in logs.values())})", ""]
    for r, efc, pts in targets:
        threads = sorted({v["threads"] for p in pts for k, v in p.items() if k.startswith("replay@")}, reverse=True)
        for t in threads:
            md += [f"## Recall {r}, efC {efc}, replay on {t} thread{'s' if t > 1 else ''}", "",
                   "| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |",
                   "|---" * 10 + "|"]
            for code, rn in rungs:
                p = next((p for p in pts if p["rung"] == rn), None)
                if p is None:
                    continue
                line, v = row(code, rn, p, f"replay@{t}")
                md.append(line)
                out.setdefault(str(r), {}).setdefault(str(t), {})[rn] = v
            md.append("")
    md += ["us/query = thread-microseconds per query (wall time x threads / queries); distance = full - replay of the",
           "recorded distances; pruning check = replay - replay of distances and pruning decisions; traversal =",
           "the rest (heaps, visited set, graph reads, query scatter). ns/call = kernel time per traversal distance",
           "call. Recall and QPS: the measured batch@64 pass. replay ok = both replays reproduced the recorded path",
           "exactly.", ""]
    (RES / f"{stem}.md").write_text("\n".join(md))
    (RES / f"{stem}.json").write_text(json.dumps({"dataset": ds, "logs": [f.name for f in logs.values()],
                                                           "split": out}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
