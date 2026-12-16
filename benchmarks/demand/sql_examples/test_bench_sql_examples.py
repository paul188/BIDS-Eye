"""How much the SQL model's few-shot examples matter, as benchmark runs.

The run itself happens on the server: replay_run.py with --sql live and
--examples <level> (README.md here). This test scores the file it writes on
the demand gold and logs the run as component demand.sql_examples, with the
level and the recording of the plans as switches. So each level is compared
with its own last run, and report.py lays the levels side by side:

    python -m pytest benchmarks/demand/sql_examples --bench --record \
        --demand-run benchmarks/demand/sql_examples/raw/<plans>_exact_1.json.gz

One case per request of ladder.yaml. Requests the compiler answered without
the SQL model are kept as cases (marked sql_path compiled) but left out of
the metrics: no example reached them.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from tracking import HashSplit, Item

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import example_ladder  # noqa: E402
from test_bench_demand import TRUTH, _metrics, run_state, score_request  # noqa: E402

COMPONENT = "demand.sql_examples"
SPLITTER = HashSplit(dev=100, validation=0, test=0, salt="demand.sql_examples")


def read_run(path: Path) -> Dict[str, Any]:
    """A replay_run.py result; raw/ keeps them gzipped."""
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    return json.loads(text)


def switches(meta: Dict[str, Any]) -> Dict[str, Any]:
    """What makes two runs comparable case by case: same level, same plans,
    and whether the SQL model named the filter lines (FILTER_REFS; only when
    on, so runs from before the switch compare with runs with it off)."""
    if not meta.get("examples"):
        raise ValueError("the run file has no examples level (meta.examples): "
                         "run replay_run.py with --examples")
    recording = (meta.get("recording") or {}).get("sha256") or ""
    named = {"filter_refs": True} if meta.get("filter_refs") else {}
    return {"examples": meta["examples"], "plans": recording[:12],
            "rerank": bool(meta.get("rerank_enabled")), **named}


def score(truth: Dict[str, Any], result: Dict[str, Any] | None, catalogue: set | None) -> Item:
    item = score_request(truth, result, catalogue)
    details = dict(item.result or {})
    if result is not None:
        details["sql_path"] = result.get("sql_path", "unknown")
        details["model_sql"] = result.get("model_sql")
        details["examples_shown"] = result.get("examples_shown", [])
    return Item(item.id, ok=item.ok, result=details, expected=item.expected, score=item.score)


def metrics(items: List[Item]) -> Dict[str, float]:
    """The demand metrics over the requests the SQL model wrote, and how many those were."""
    written = [i for i in items if (i.result or {}).get("sql_path") == "model"]
    out = _metrics(written)
    out["model_written"] = float(len(written))
    return out


@pytest.mark.bench
def test_sql_examples(record, request) -> None:
    run_file = request.config.getoption("--demand-run")
    if run_file is None:
        pytest.skip("give a replay_run.py --examples result with --demand-run")
    data = read_run(Path(run_file))
    meta = data.get("meta") or {}
    results = {r["id"]: r for r in data["results"]}
    gold = json.loads(TRUTH.read_text())
    truth = gold["queries"]
    catalogue = set(gold.get("catalogue") or []) or None
    ladder = example_ladder.load()

    rec = record(COMPONENT, data=example_ladder.LADDER, splitter=SPLITTER,
                 switches=switches(meta), **run_state(meta))
    for rid in rec.select(sorted(ladder), key=str):
        rec.add(score({"id": rid, **truth[rid]}, results.get(rid), catalogue))
    outcome = rec.finish(metrics(rec.items))
    assert outcome.run.items > 0
    if outcome.comparison.regressed:
        pytest.fail(outcome.comparison.summary(), pytrace=False)


# ── The ladder and the scoring (always run) ───────────────────────────────────

def test_the_ladder_names_gold_requests_word_for_word() -> None:
    """Level exact shows the request as the user typed it, so the text must be the run's."""
    import yaml
    asked = {q["id"]: q["question"] for q in
             yaml.safe_load((HERE.parent / "demand_first_run.yaml").read_text())["queries"]}
    truth = json.loads(TRUTH.read_text())["queries"]
    for rid, entry in example_ladder.load().items():
        assert rid in truth and rid in asked, f"{rid}: not a request of the demand gold"
        assert entry["question"] == asked[rid], f"{rid}: question differs from demand_first_run.yaml"


def test_every_ladder_sql_passes_the_static_guard() -> None:
    """As pick_examples does for the pool: an example the guard rejects would never be shown."""
    guard = pytest.importorskip("services.query_guard")
    for rid, entry in example_ladder.load().items():
        sqls = [("reference_sql", entry["reference_sql"])]
        for level in example_ladder.HAND_WRITTEN:
            sqls += [(f"{level} {n}", e["sql"]) for n, e in enumerate(entry[level])]
        for what, sql in sqls:
            reason = guard.check_static(sql.replace("{{COLS}}", "d.id"))
            assert reason is None, f"{rid} {what}: {reason}"


ENTRY = {"question": "q", "reference_sql": "SELECT {{COLS}} FROM t",
         "same_shape": [{"question": "s", "sql": "SELECT {{COLS}} FROM s"}],
         "partial": [{"question": "p", "sql": "SELECT {{COLS}} FROM p"}]}
POOL = {"a": [{"question": f"a{n}", "sql": "x"} for n in range(6)], "b": [{"question": "b0", "sql": "y"}]}


def picker(pool, families):
    return [e for f in families for e in pool.get(f, [])]


def test_each_level_shows_its_examples() -> None:
    def shown(level):
        return [e["question"] for e in example_ladder.examples_for(level, ENTRY, POOL, ["a"], picker)]
    assert shown("production") == ["a0", "a1", "a2", "a3", "a4"]
    assert shown("exact") == ["q", "a0", "a1", "a2", "a3"]
    assert shown("same_shape") == ["s", "a0", "a1", "a2", "a3"]
    assert shown("partial") == ["p", "a0", "a1", "a2", "a3"]
    assert shown("unrelated") == ["b0"]
    assert shown("none") == []
    with pytest.raises(example_ladder.LadderError):
        shown("best")


def test_a_bad_ladder_entry_is_refused() -> None:
    with pytest.raises(example_ladder.LadderError, match="request itself"):
        example_ladder.check_entry("x", {**ENTRY, "partial": [{"question": "Q", "sql": "SELECT {{COLS}} FROM p"}]})
    with pytest.raises(example_ladder.LadderError, match="COLS"):
        example_ladder.check_entry("x", {**ENTRY, "reference_sql": "SELECT d.id FROM t"})
    with pytest.raises(example_ladder.LadderError, match="no same_shape"):
        example_ladder.check_entry("x", {**ENTRY, "same_shape": []})


def test_only_model_written_requests_count() -> None:
    gold = {"id": "q1", "relevant": ["a"], "not_relevant": ["x"], "method": "judged"}
    written = score(gold, {"returned": ["a"], "sql_path": "model", "model_sql": "SELECT 1"}, None)
    compiled = score({**gold, "id": "q2"}, {"returned": [], "sql_path": "compiled"}, None)
    got = metrics([written, compiled])
    assert got["recall"] == 1.0 and got["model_written"] == 1.0
    assert written.result["model_sql"] == "SELECT 1"


def test_a_gzipped_run_reads_like_a_plain_one(tmp_path) -> None:
    run = {"meta": {"examples": "none"}, "results": []}
    plain, packed = tmp_path / "r.json", tmp_path / "r.json.gz"
    plain.write_text(json.dumps(run))
    packed.write_bytes(gzip.compress(json.dumps(run).encode()))
    assert read_run(plain) == read_run(packed) == run


def test_runs_of_one_level_and_plan_recording_compare() -> None:
    meta = {"examples": "exact", "recording": {"sha256": "abcdef0123456789"}}
    assert switches(meta) == {"examples": "exact", "plans": "abcdef012345", "rerank": False}
    assert switches({**meta, "filter_refs": True})["filter_refs"] is True
    with pytest.raises(ValueError, match="examples"):
        switches({"recording": {}})
