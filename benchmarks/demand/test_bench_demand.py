"""The 70 real requests (gold/) as benchmark runs.

The search itself runs where the database is (the server), with
replay_run.py (no model calls) or record_run.py (live models). This test
scores the file it writes and logs the run:

    python -m pytest benchmarks/demand --bench --demand-run replay.json [--record]

One case per request. Its score is the recall: the share of the request's
right datasets the search found. A case is "ok" when it found all of them
(or, for a request with no right dataset, returned nothing). The test fails
when a request scores lower than in the last logged run of the same kind
(same recording or live models).

All requests form one development collection. Search changes before
2026-11-30 were tuned on every one of them, so no part of the set is an
unbiased test set; that needs new requests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

import pytest

from tracking import CodeState, DatabaseState, HashSplit, Item, LlmMode, LlmState, Recording, Split

HERE = Path(__file__).resolve().parent
TRUTH = HERE / "gold" / "requests_truth.json"
# Every request is a development case: see the module text.
SPLITTER = HashSplit(dev=100, validation=0, test=0, salt="demand.gold")
PAGE = 20

sys.path.insert(0, str(HERE.parent / "recall"))
from eval_recall import decided, ndcg  # noqa: E402


def score_request(truth: Dict[str, Any], result: Optional[Dict[str, Any]],
                  catalogue: Optional[set] = None) -> Item:
    """One request: what the search found against the gold answer.

    catalogue: the datasets the gold covers (requests_truth.json names them).
    """
    relevant = set(truth["relevant"])
    partial = set(truth.get("partially_relevant", []))
    not_relevant = set(truth.get("not_relevant", []))
    expected = sorted(relevant)
    if result is None:
        return Item(truth["id"], ok=False, result={"error": "not in this run"}, expected=expected,
                    score=0.0 if relevant else None)
    returned: List[str] = result.get("returned") or []
    found = [a for a in returned if a in relevant]
    wrong = [a for a in returned if a in not_relevant]
    # As eval_recall.py: precision over the returned datasets whose label is
    # known. A dataset nobody has read for the request counts neither way.
    judged = decided(truth, catalogue)
    unread = [a for a in returned if judged is not None and a not in judged]
    judged_returned = len(returned) - len(unread)
    summary = {
        "returned": len(returned),
        "missed": sorted(relevant - set(found)),
        "wrong": len(wrong),             # returned, but judged not relevant
        "wrong_first": wrong[:20],
        "judged_returned": judged_returned,
        "unread": len(unread),           # returned, label not known: read them (gold/full_read)
        "unread_first": unread[:20],
        "in_first_page": len(set(returned[:PAGE]) & relevant),
        "ndcg": ndcg(returned, relevant, partial),
    }
    if result.get("error"):
        summary["error"] = result["error"]
    if result.get("fallback"):
        summary["fallback"] = True
    if not relevant:
        return Item(truth["id"], ok=not returned, result=summary, expected=expected, score=None)
    recall = len(found) / len(relevant)
    return Item(truth["id"], ok=recall == 1.0, result=summary, expected=expected, score=recall)


def _metrics(items: List[Item]) -> Dict[str, float]:
    scored = [i for i in items if i.score is not None]
    if not scored:
        return {}
    ndcgs = [i.result["ndcg"] for i in scored if i.result.get("ndcg") is not None]
    first_page = [i.result["in_first_page"] / min(len(i.expected), PAGE)
                  for i in scored if "in_first_page" in i.result]
    precision = []
    for i in scored:
        right = len(i.expected) - len(i.result.get("missed", i.expected))
        if i.result.get("judged_returned"):
            precision.append(right / i.result["judged_returned"])
    out = {"recall": mean(i.score for i in scored),
           "all_found": sum(i.ok for i in scored) / len(scored),
           "found_none": float(sum(i.score == 0 for i in scored)),
           "errors": float(sum("error" in (i.result or {}) for i in items)),
           "unread_returned": float(sum(i.result.get("unread", 0) for i in items if i.result))}
    if first_page:
        out["recall_at_20"] = mean(first_page)
    if ndcgs:
        out["ndcg_at_10"] = mean(ndcgs)
    if precision:
        out["precision"] = mean(precision)
    return out


def run_state(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Code, model and database of a run file, from the meta its run script wrote."""
    if not meta.get("code_commit"):
        raise ValueError("the run file does not say which code ran (meta.code_commit); "
                         "re-run it with the current replay_run.py or record_run.py")
    state: Dict[str, Any] = {"code": CodeState(commit=meta["code_commit"], dirty=False)}
    models = ",".join(meta.get("models") or []) or "unknown"
    if meta.get("llm_mode") == "replayed":
        rec = meta.get("recording") or {}
        state["llm"] = LlmState(LlmMode.REPLAYED, models,
                                recording=Recording(rec.get("path", ""), rec.get("sha256", "")))
    else:
        state["llm"] = LlmState(LlmMode.LIVE, models)
    if meta.get("database_state"):
        state["database"] = DatabaseState(**meta["database_state"])
    return state


@pytest.mark.bench
def test_demand(record, request) -> None:
    run_file = request.config.getoption("--demand-run")
    if run_file is None:
        pytest.skip("give a replay or record result with --demand-run")
    if request.config.getoption("--split") != Split.DEV.value:
        pytest.fail("the demand gold is one development collection; it has no validation or test split",
                    pytrace=False)
    data = json.loads(Path(run_file).read_text())
    meta = data.get("meta") or {}
    results = {r["id"]: r for r in data["results"]}
    gold = json.loads(TRUTH.read_text())
    truth = gold["queries"]
    catalogue = set(gold.get("catalogue") or []) or None

    rec = record("demand.gold", data=TRUTH, splitter=SPLITTER,
                 switches={"rerank": bool(meta.get("rerank_enabled"))}, **run_state(meta))
    for qid in rec.select(sorted(truth), key=str):
        rec.add(score_request({"id": qid, **truth[qid]}, results.get(qid), catalogue))
    outcome = rec.finish(_metrics(rec.items))
    assert outcome.run.items > 0
    if outcome.comparison.regressed:
        pytest.fail(outcome.comparison.summary(), pytrace=False)


# ── The scoring itself (always runs) ──────────────────────────────────────────

GOLD = {"id": "q1", "relevant": ["a", "b"], "partially_relevant": ["c"], "not_relevant": ["x"],
        "method": "judged"}


def test_a_request_scores_its_recall() -> None:
    item = score_request(GOLD, {"returned": ["x", "a", "zz"]})
    assert item.score == 0.5 and not item.ok
    assert item.result["missed"] == ["b"] and item.result["wrong"] == 1
    assert item.result["judged_returned"] == 2      # zz was never judged
    assert score_request(GOLD, {"returned": ["b", "a"]}).ok


def test_an_unread_dataset_counts_neither_way() -> None:
    item = score_request(GOLD, {"returned": ["a", "zz"]})
    assert item.result["unread"] == 1 and item.result["wrong"] == 0
    assert _metrics([item])["precision"] == 1.0 and _metrics([item])["unread_returned"] == 1


def test_a_rule_decides_only_the_datasets_of_the_gold_catalogue() -> None:
    rule = {"id": "q3", "relevant": ["a"], "method": "structural"}
    assert score_request(rule, {"returned": ["a", "new"]}, catalogue={"a", "b"}).result["unread"] == 1
    assert score_request(rule, {"returned": ["a", "new"]}).result["unread"] == 0


def test_a_request_missing_from_the_run_counts_as_nothing_found() -> None:
    item = score_request(GOLD, None)
    assert item.score == 0.0 and item.result == {"error": "not in this run"}


def test_a_request_without_right_answers_is_ok_only_when_empty() -> None:
    empty = {"id": "q2", "relevant": [], "method": "judged"}
    assert score_request(empty, {"returned": []}).ok
    assert not score_request(empty, {"returned": ["a"]}).ok
    assert score_request(empty, {"returned": []}).score is None


def test_metrics_match_eval_recall() -> None:
    items = [score_request(GOLD, {"returned": ["x", "a"]}), score_request(GOLD, {"returned": ["a", "b"]})]
    got = _metrics(items)
    assert got["recall"] == 0.75 and got["precision"] == 0.75 and got["all_found"] == 0.5


def test_a_run_file_must_say_which_code_ran() -> None:
    with pytest.raises(ValueError, match="code_commit"):
        run_state({"label": "old run"})
    state = run_state({"code_commit": "abc", "llm_mode": "replayed", "models": ["m"],
                       "recording": {"path": "r.json", "sha256": "h"}})
    assert state["llm"].mode is LlmMode.REPLAYED and state["llm"].recording.path == "r.json"
