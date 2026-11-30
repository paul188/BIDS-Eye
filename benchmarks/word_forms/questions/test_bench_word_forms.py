"""Word forms per question (run.py here) as benchmark runs.

    python -m pytest benchmarks/word_forms --bench [--record] [--split validation]

Two components, neither needs a database or a model:

    word_forms.lookup  per question: question_words() looks up every search
                       word and passes the trap checks
    word_forms.lists   per truth row: the forms a search accepts with
                       stem_collisions.yaml and word_form_pairs.json, on the
                       catalogue frozen in evidence.json

The model step (run.py --model) is not a benchmark run yet.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from tracking import DatabaseState, HashSplit, Item, file_sha256

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "questions.yaml"
EVIDENCE = HERE / "evidence.json"
SPLITTER = HashSplit(salt="word_forms.questions")


def _scorer():
    spec = importlib.util.spec_from_file_location("word_forms_questions_run", HERE / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def scorer():
    return _scorer()


@pytest.fixture(scope="module")
def questions():
    return yaml.safe_load(QUESTIONS.read_text())["questions"]


def _frozen_catalogue(meta: dict) -> DatabaseState:
    """evidence.json stands in for the database: its fetch time and content."""
    return DatabaseState(revision=None, datasets=int(meta["datasets"]), last_indexed=meta["fetched"],
                         fingerprint=file_sha256(EVIDENCE))


def _shares(**counts) -> dict:
    """name=(ok, total) -> name: ok/total; a name with no cases in the split is left out."""
    return {name: ok / total for name, (ok, total) in counts.items() if total}


@pytest.mark.bench
def test_lookup(record, scorer, questions) -> None:
    rec = record("word_forms.lookup", data=QUESTIONS, splitter=SPLITTER,
                 switches={"tokenizer": "current"})
    words_total = words_found = checks = checks_ok = 0
    for item in rec.select(questions, key=lambda q: q["id"]):
        case = scorer.lookup_case(item, scorer.TOKENIZERS["current"](item["question"]))
        search = item.get("search_words", [])
        words_total += len(search)
        words_found += len(search) - len(case["missed"])
        checks += case["trap_checks"]
        checks_ok += case["trap_checks"] - len(case["trap_failures"])
        rec.add(Item(item["id"], ok=not case["missed"] and not case["trap_failures"],
                     result={"missed": case["missed"], "trap_failures": case["trap_failures"]},
                     expected={"search_words": search,
                               "must_look_up": item.get("must_look_up", []),
                               "must_not_look_up": item.get("must_not_look_up", [])}))
    outcome = rec.finish(_shares(search_words_found=(words_found, words_total),
                                 trap_checks=(checks_ok, checks)))
    assert outcome.run.items > 0
    if outcome.comparison.regressed:
        pytest.fail(outcome.comparison.summary(), pytrace=False)


@pytest.mark.bench
def test_lists(record, scorer, questions) -> None:
    evidence, meta = scorer.load_evidence(EVIDENCE)
    rec = record("word_forms.lists", data=QUESTIONS, splitter=SPLITTER,
                 switches={"tokenizer": "current", "method": "lists"},
                 database=_frozen_catalogue(meta))
    tokenize = scorer.TOKENIZERS["current"]
    results = {"right": 0, "wrong_split": 0, "wrong_merge": 0}
    for item in rec.select(questions, key=lambda q: q["id"]):
        q_evidence = scorer.question_evidence(item["question"], evidence, tokenize)
        decided = scorer.wf.decide(q_evidence, [])
        for row in scorer.score_rows(item, decided, evidence, stem_only=False):
            if row["result"] == "absent":       # the catalogue has no other form
                continue
            results[row["result"]] += 1
            # Two blind labels can judge the same pair (p096, p129): the label is part of the id.
            rec.add(Item(f"{row['id']}:{row['word']}->{'/'.join(row['other'])}@{row['by']}",
                         ok=row["result"] == "right", result=row["result"],
                         expected={"match": row["truth"], "by": row["by"]}))
    total = sum(results.values())
    outcome = rec.finish(_shares(**{name: (n, total) for name, n in results.items()}))
    assert outcome.run.items > 0
    if outcome.comparison.regressed:
        pytest.fail(outcome.comparison.summary(), pytrace=False)
