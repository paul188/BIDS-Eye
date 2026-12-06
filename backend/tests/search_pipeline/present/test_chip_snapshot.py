"""The chips and highlights of every generated query in the benchmark results
(benchmarks/**/*.json, 949 queries on 2026-11-26), compared with a saved copy.

A change to how chips read or word a condition shows up here query by query.
After an intended change, write the copy again and review its diff:

    UPDATE_CHIP_SNAPSHOT=1 python3 -m pytest tests/search_pipeline/present/test_chip_snapshot.py
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

from search_pipeline.present.chips import describe
from search_pipeline.present.highlights import highlight_terms

_SNAPSHOT = Path(__file__).resolve().parents[2] / "data" / "chip_snapshot.json.gz"
_BENCHMARKS = Path(__file__).resolve().parents[4] / "benchmarks"


def _benchmark_sql() -> list:
    found = set()

    def walk(value) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if (isinstance(item, str) and "sql" in key.lower()
                        and item.lstrip().upper().startswith(("SELECT", "WITH"))):
                    found.add(item)
                else:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for path in sorted(_BENCHMARKS.glob("**/*.json")):
        try:
            walk(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return sorted(found)


def _described(sql: str) -> dict:
    return {"chips": [chip.model_dump(mode="json") for chip in describe(sql)],
            "highlights": [list(term) for term in highlight_terms(sql)]}


def test_chips_of_the_benchmark_queries_are_as_saved():
    if os.environ.get("UPDATE_CHIP_SNAPSHOT"):
        current = {sql: _described(sql) for sql in _benchmark_sql()}
        _SNAPSHOT.parent.mkdir(exist_ok=True)
        with gzip.open(_SNAPSHOT, "wt", encoding="utf-8") as out:
            json.dump(current, out, ensure_ascii=False, indent=1, sort_keys=True)
    with gzip.open(_SNAPSHOT, "rt", encoding="utf-8") as saved_file:
        saved = json.load(saved_file)
    changed = [sql for sql, expected in saved.items() if _described(sql) != expected]
    assert not changed, f"{len(changed)} of {len(saved)} queries changed; first: {changed[0][:300]}"
