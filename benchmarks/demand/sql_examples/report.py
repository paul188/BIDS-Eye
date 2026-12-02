#!/usr/bin/env python3
"""The levels side by side, from the logged runs (benchmarks/runs/).

    python benchmarks/demand/sql_examples/report.py [--plans <first 12 of the recording hash>]

Prints Markdown: one row per level (mean over its repeated runs, and the
spread between them), then F1 per request and level. Everything comes from
runs.jsonl and items/, which are in git, so the table can always be rebuilt.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from tracking import RunLog  # noqa: E402
from example_ladder import LEVELS  # noqa: E402

COMPONENT = "demand.sql_examples"
COLUMNS = ("recall", "precision", "f1", "all_found", "found_none", "errors")


def _fmt(values: List[float]) -> str:
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{mean(values):.2f} ±{(max(values) - min(values)) / 2:.2f}"


def report(log: RunLog, plans: Optional[str] = None) -> str:
    runs = [r for r in log.runs(COMPONENT) if plans is None or r.switches.get("plans") == plans]
    if not runs:
        return f"no logged {COMPONENT} runs" + (f" for plans {plans}" if plans else "")
    recordings = sorted({r.switches.get("plans") for r in runs})
    if len(recordings) > 1:
        return ("runs on several plan recordings: " + ", ".join(recordings)
                + "; choose one with --plans")
    by_level: Dict[str, list] = defaultdict(list)
    for run in runs:
        by_level[run.switches["examples"]].append(run)
    levels = [lv for lv in LEVELS if lv in by_level]

    first = runs[0]
    lines = [f"Plans {recordings[0]}, code {first.code.commit[:10]}, "
             f"model {first.llm.model if first.llm else '–'}; "
             f"{int(first.metrics.get('model_written', 0))} requests written by the SQL model.", "",
             "| level | runs | " + " | ".join(COLUMNS) + " |",
             "|---|---|" + "---|" * len(COLUMNS)]
    for level in levels:
        cells = [_fmt([r.metrics[c] for r in by_level[level] if c in r.metrics]) for c in COLUMNS]
        lines.append(f"| {level} | {len(by_level[level])} | " + " | ".join(cells) + " |")

    # F1 per request, mean over the level's runs; compiled requests are marked.
    f1: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    compiled = set()
    for level in levels:
        for run in by_level[level]:
            for item in log.items(run.run_id):
                result = item.result or {}
                if result.get("sql_path") != "model":
                    compiled.add(item.id)
                elif result.get("f1") is not None:
                    f1[item.id][level].append(result["f1"])
    lines += ["", "F1 per request:", "", "| request | " + " | ".join(levels) + " |",
              "|---|" + "---|" * len(levels)]
    for rid in sorted(f1):
        lines.append(f"| {rid} | " + " | ".join(_fmt(f1[rid][lv]) for lv in levels) + " |")
    if compiled:
        lines += ["", "Compiled without the SQL model in some run (not counted): " + ", ".join(sorted(compiled))]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plans", help="the plans switch of the runs to show")
    args = parser.parse_args()
    print(report(RunLog(), args.plans))


if __name__ == "__main__":
    main()
