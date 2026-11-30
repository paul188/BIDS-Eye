#!/usr/bin/env python3
"""Merge judged terms into terms.jsonl, the test set.

    python benchmarks/vocabulary/build_gold.py JUDGED.jsonl [...] [--judged-by NAME]

Each input line: {"field", "term", "expect": {column: {must, may, must_not}}, "note"}
(JUDGING.md). Checked here: every term of candidates.json judged once, the
columns fit the field, every code exists in that column of the vocabulary.
Sources and the old notes come from candidates.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_candidates import reference, vocabulary
from vocab_lookup import SCAN_FIELDS

HERE = Path(__file__).resolve().parent
OUT = HERE / "terms.jsonl"

# Returned codes the judges could not place: their entries' keys differ from
# the code (field_maps -> field_map_general), so the judges' lists lacked them.
PLACED = [
    {"field": "scan", "term": t, "column": "suffix", "code": "field_map_general", "list": "must"}
    for t in ("B0 field map", "fieldmaps", "fieldmaps for B0 correction", "field maps")
] + [
    {"field": "scan", "term": t, "column": "task", "code": "theory_of_mind", "list": "must"}
    for t in ("mentalizing", "theory of mind", "ToM")
] + [
    {"field": "scan", "term": t, "column": "task", "code": "social_task_general", "list": "may"}
    for t in ("social interaction task", "social decision making")
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("judged", type=Path, nargs="+")
    ap.add_argument("--judged-by", default="claude 2026-11-30")
    args = ap.parse_args()

    candidates = {(t["field"], t["term"]): t for t in
                  json.loads((HERE / "candidates.json").read_text())["terms"]}
    vocab, ref = vocabulary(), reference()
    # An entry's standard_code is what the lookup returns; it can differ from
    # the entry's key (amyotrophic_lateral_sclerosis -> als_general).
    known = {col: set(vocab[col]) | set(ref.get(col, {}))
             | {e.get("standard_code") for e in vocab[col].values() if e.get("standard_code")}
             for col in ("diagnosis",) + SCAN_FIELDS}

    # The judges saw entries by key; the lookup returns standard_code.
    returned_as = {col: {k: e["standard_code"] for k, e in vocab[col].items()
                         if e.get("standard_code") and e["standard_code"] != k}
                   for col in ("diagnosis",) + SCAN_FIELDS}
    placed = {(c["field"], c["term"], c["column"]): c for c in PLACED}

    cases, problems = {}, []
    for path in args.judged:
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            j = json.loads(line)
            key = (j["field"], j["term"])
            where = f"{path.name}:{n} {key}"
            if key not in candidates:
                problems.append(f"{where}: not a candidate term")
                continue
            if key in cases:
                problems.append(f"{where}: judged twice")
            columns = ("diagnosis",) if j["field"] == "diagnosis" else SCAN_FIELDS
            if set(j["expect"]) != set(columns):
                problems.append(f"{where}: columns {sorted(j['expect'])}")
                continue
            expect = {}
            for col in columns:
                lists = {k: list(dict.fromkeys(returned_as[col].get(c, c)
                                               for c in j["expect"][col].get(k) or []))
                         for k in ("must", "may", "must_not")}
                extra = placed.get((j["field"], j["term"], col))
                if extra and extra["code"] not in sum(lists.values(), []):
                    lists[extra["list"]].append(extra["code"])
                clash = set(lists["must"]) & (set(lists["may"]) | set(lists["must_not"]))
                if clash:
                    problems.append(f"{where}: {col} codes in two lists {sorted(clash)}")
                unknown = [c for codes in lists.values() for c in codes if c not in known[col]]
                if unknown:
                    problems.append(f"{where}: unknown {col} codes {unknown}")
                expect[col] = lists
            c = candidates[key]
            cases[key] = {"id": f"{j['field']}:{j['term']}", "field": j["field"], "term": j["term"],
                          "sources": c["sources"], "expect": expect,
                          "note": "; ".join(x for x in (c.get("note"), j.get("note")) if x),
                          "judged_by": args.judged_by, "reviewed": False}
    missing = [k for k in candidates if k not in cases]
    if missing:
        problems.append(f"{len(missing)} candidate terms not judged, e.g. {missing[:5]}")
    if problems:
        raise SystemExit("\n".join(problems))
    order = list(candidates)
    with OUT.open("w") as out:
        for key in order:
            out.write(json.dumps(cases[key], ensure_ascii=False) + "\n")
    print(f"{len(cases)} terms -> {OUT}")


if __name__ == "__main__":
    main()
