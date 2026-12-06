"""The vocabulary lookup (term -> codes) as benchmark runs.

    python -m pytest benchmarks/vocabulary --bench [--record] [--split validation]

One case per term of terms.jsonl. No model and no database: the lookup is
code (backend/vocabulary/lookup/retriever.py) over the vocabulary files. How the
expected codes were judged: JUDGING.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tracking import HashSplit, Item

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vocab_score import metrics, score_term  # noqa: E402

TERMS = HERE / "terms.jsonl"
SPLITTER = HashSplit(salt="vocabulary.terms")


def load_cases():
    return [json.loads(line) for line in TERMS.read_text().splitlines() if line.strip()]


@pytest.mark.bench
def test_vocabulary_lookup(record) -> None:
    from vocab_lookup import resolve

    cases = {c["id"]: c for c in load_cases()}
    rec = record("vocabulary.lookup", data=TERMS, splitter=SPLITTER)
    for case in rec.select(cases.values(), key=lambda c: c["id"]):
        rec.add(score_term(case, resolve(case["field"], case["term"])))
    outcome = rec.finish(metrics(rec.items, cases))
    assert outcome.run.items > 0
    if outcome.comparison.regressed:
        pytest.fail(outcome.comparison.summary(), pytrace=False)


# ── The scoring itself (always runs) ──────────────────────────────────────────

CASE = {"id": "scan:fMRI", "field": "scan", "term": "fMRI",
        "expect": {"datatype": {"must": ["functional_mri"], "may": [], "must_not": []},
                   "suffix": {"must": ["bold"], "may": ["sbref"], "must_not": ["t1w"]},
                   "task": {"must": [], "may": [], "must_not": ["rest"]}}}


def test_all_right() -> None:
    item = score_term(CASE, {"datatype": ["functional_mri"], "suffix": ["bold", "sbref"]})
    assert item.ok and item.score == 1.0 and item.result == {}


def test_a_missed_and_a_wrong_code() -> None:
    item = score_term(CASE, {"datatype": ["functional_mri"], "suffix": ["t1w"], "task": ["rest", "x"]})
    assert not item.ok
    assert item.result["suffix"] == {"missed": ["bold"], "wrong": ["t1w"]}
    assert item.result["task"] == {"wrong": ["rest"], "unjudged": ["x"]}
    assert item.score == 1 / 4          # 1 of 2 must found; 2 wrong codes returned


def test_nothing_asked_nothing_returned_is_right() -> None:
    case = {"id": "diagnosis:patients", "expect": {"diagnosis": {"must": [], "may": [], "must_not": []}}}
    assert score_term(case, {}) == Item("diagnosis:patients", True, {}, case["expect"], 1.0)


def test_the_gold_file_is_well_formed() -> None:
    if not TERMS.exists():
        pytest.skip("terms.jsonl not built yet")
    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        assert c["id"] == f"{c['field']}:{c['term']}"
        columns = {"diagnosis"} if c["field"] == "diagnosis" else {"datatype", "suffix", "task"}
        assert set(c["expect"]) == columns, c["id"]
        for column in c["expect"].values():
            lists = [set(column[k]) for k in ("must", "may", "must_not")]
            assert not (lists[0] & lists[1] or lists[0] & lists[2] or lists[1] & lists[2]), c["id"]
