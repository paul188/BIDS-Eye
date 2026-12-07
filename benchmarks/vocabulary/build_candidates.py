#!/usr/bin/env python3
"""Collect the terms of the vocabulary test set and, per term, the codes to judge.

    python benchmarks/vocabulary/build_candidates.py   # writes candidates.json

Terms, deduplicated by field and lower case:
  planner     the planner's diagnosis and scan terms in recorded runs of the
              real requests and easy searches (planner_terms.json)
  known_error known lookup mistakes (strict xfails in test_retriever_precision.py)
  old_gold    benchmarks/ground_truth/rag_terms*.jsonl (written by a model in
              April 2026; its answers are not trusted, only its terms)

Codes to judge per term and column: what the lookup returns now, plus the
closest vocabulary entries by name (rapidfuzz WRatio over labels and
synonyms), so a right code the lookup misses can be found. Diagnosis,
datatype and suffix are small lists; the judge sees them whole.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import yaml
from rapidfuzz import fuzz, process

from vocab_lookup import REPO, SCAN_FIELDS, resolve

HERE = Path(__file__).resolve().parent
OUT = HERE / "candidates.json"
CLOSEST = {"diagnosis": 10, "datatype": 6, "suffix": 8, "task": 15}

KNOWN_ERRORS = [
    ("diagnosis", "type 2 diabetes", "resolves to type 1 diabetes"),
    ("diagnosis", "pain", "resolves to fibromyalgia"),
    ("diagnosis", "palsy", "resolves to Parkinson's disease"),
    ("scan", "task-based", "resolves to a release-from-suppression task (qf29)"),
    ("scan", "CT", "found PET through the PET-CT synonyms (qf40)"),
]
OLD_FIELD = {"diagnosis": "diagnosis", "task": "scan", "datatype": "scan", "suffix": "scan"}


def vocabulary() -> Dict[str, Dict[str, dict]]:
    return yaml.safe_load((REPO / "backend/vocabulary/lists/value_mappings.yaml").read_text())


def reference() -> Dict[str, Dict[str, dict]]:
    """Official names (MeSH, Cognitive Atlas): the lookup's second source."""
    return yaml.safe_load((REPO / "backend/vocabulary/lists/reference_vocabulary.yaml").read_text())


def names(entry: dict) -> List[str]:
    out = [entry.get("label") or "", entry.get("short_label") or ""]
    out += [s["term"] if isinstance(s, dict) else str(s) for s in entry.get("synonyms") or []]
    return [n for n in out if n]


def terms() -> List[dict]:
    chosen: Dict[tuple, dict] = {}

    def add(field: str, term: str, source: str, note: str = "") -> None:
        key = (field, term.strip().lower())
        if key in chosen:
            chosen[key]["sources"].append(source)
        else:
            chosen[key] = {"field": field, "term": term.strip(), "sources": [source], "note": note}

    for field, term, note in KNOWN_ERRORS:
        add(field, term, "known_error", note)
    planner = json.loads((HERE / "planner_terms.json").read_text())
    for field in ("diagnosis", "scan"):
        for term in planner.get(field, []):
            add(field, term, "planner")
    for name in ("rag_terms.jsonl", "rag_terms_200.jsonl"):
        for line in (REPO / "benchmarks/ground_truth" / name).read_text().splitlines():
            entry = json.loads(line)
            if entry["field"] in OLD_FIELD:
                add(OLD_FIELD[entry["field"]], entry["term"], "old_gold")
    return list(chosen.values())


def main() -> None:
    vocab = vocabulary()
    index = {column: {code: names(entry) for code, entry in vocab[column].items()}
             for column in ("diagnosis",) + SCAN_FIELDS}
    choices = {column: [(code, n) for code, ns in codes.items() for n in ns]
               for column, codes in index.items()}
    out = []
    for item in terms():
        now = resolve(item["field"], item["term"])
        columns = ("diagnosis",) if item["field"] == "diagnosis" else SCAN_FIELDS
        judge = {}
        for column in columns:
            hits = process.extract(item["term"], [n for _, n in choices[column]], scorer=fuzz.WRatio,
                                   limit=CLOSEST[column] * 4)
            closest: List[str] = []
            for _, _, i in hits:
                code = choices[column][i][0]
                if code not in closest:
                    closest.append(code)
            judge[column] = {"returned": now.get(column, []), "closest": closest[:CLOSEST[column]]}
        out.append({**item, "codes": judge})
    ref = reference()
    labels = {column: {**{code: entry.get("label") for code, entry in ref.get(column, {}).items()},
                       **{code: entry.get("label") for code, entry in vocab[column].items()}}
              for column in index}
    OUT.write_text(json.dumps({"terms": out, "labels": labels}, indent=1, ensure_ascii=False))
    print(f"{len(out)} terms -> {OUT}")


if __name__ == "__main__":
    main()
