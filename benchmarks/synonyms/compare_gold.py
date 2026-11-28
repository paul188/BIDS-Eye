"""Compare gold runs of a change with baseline runs (run_gold_on_server.sh output).

Prints, per run, the scorer's summary line (eval_recall.py score); then the
recall change per request (mean of the change runs minus mean of the
baselines), split by whether the change run's plan used alternatives; then the
labels of the hits the change runs return and no baseline does.

Usage: python3 compare_gold.py --base basea baseb --change canda candb [--date 2026-11-23]
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "benchmarks/demand/gold"
RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--change", nargs="+", required=True)
    ap.add_argument("--date", default="2026-11-23")
    args = ap.parse_args()
    names = args.base + args.change
    path = {n: RESULTS / f"{args.date}_{n}_run.json" for n in names}

    with tempfile.NamedTemporaryFile("w", suffix=".txt") as none:
        print(f"{'run':8} {'n':>4} {'recall':>7} {'lenient':>8} {'R@20':>6} {'nDCG@10':>8} {'prec':>6} {'none':>5}")
        for n in names:
            out = subprocess.run(["python3", str(ROOT / "benchmarks/recall/eval_recall.py"), "score", str(path[n]),
                                  "--truth", str(GOLD / "requests_truth.json"), "--held-out-file", none.name],
                                 capture_output=True, text=True).stdout
            line = next(x for x in out.splitlines() if x.startswith("ALL"))
            print(f"{n:8} " + " ".join(line.split()[1:]))

    truth = json.load(open(GOLD / "requests_truth.json"))["queries"]
    read = collections.defaultdict(set)
    for line in open(GOLD / "judgments.jsonl"):
        j = json.loads(line)
        if j["source"] in ("judged", "reviewed"):
            read[j["query"]].add(j["acc"])
    runs = {n: {r["id"]: r for r in json.load(open(path[n]))["results"]} for n in names}
    recs = {n: json.load(open(RESULTS / f"{args.date}_{n}_recording.json")) for n in args.change}

    def recall(n, q):
        rel = set(truth[q]["relevant"])
        return len(rel & set(runs[n][q].get("returned") or [])) / len(rel)

    def used(n, q):
        r = recs[n].get(runs[n][q]["question"]) or {}
        return bool((r.get("plan") or {}).get("scan_term_alternatives")) or "'also')" in json.dumps(r)

    groups = collections.defaultdict(list)
    per = []
    for q, v in truth.items():
        if not v.get("scored", True) or not v["relevant"]:
            continue
        b = sum(recall(n, q) for n in args.base) / len(args.base)
        c = sum(recall(n, q) for n in args.change) / len(args.change)
        per.append((c - b, q, b, c))
        for n in args.change:
            groups["with alternatives" if used(n, q) else "without"].append(recall(n, q) - b)
    print()
    for g, xs in groups.items():
        print(f"{g:18} request-runs {len(xs):3}  mean recall change {sum(xs) / len(xs):+.1%}  "
              f"up {sum(1 for x in xs if x > 0.02)}  down {sum(1 for x in xs if x < -0.02)}")
    print("\nrequests changed by 5 points or more (mean of runs):")
    for d, q, b, c in sorted(per):
        if abs(d) >= 0.05:
            print(f"  {q:44} {b:5.0%} -> {c:5.0%}  ({d:+.0%})")

    labels = collections.Counter()
    for q, v in truth.items():
        if not v.get("scored", True):
            continue
        rel, part, unsure = set(v["relevant"]), set(v["partially_relevant"]), set(v["unsure"])
        base = set().union(*(set(runs[n][q].get("returned") or []) for n in args.base))
        for n in args.change:
            for acc in set(runs[n][q].get("returned") or []) - base:
                labels["relevant" if acc in rel else "partial" if acc in part else "unsure" if acc in unsure
                       else "judged not relevant" if acc in read[q] else "never read"] += 1
    print("\nhits of the change runs that no baseline returns (runs summed):", dict(labels))


if __name__ == "__main__":
    main()
