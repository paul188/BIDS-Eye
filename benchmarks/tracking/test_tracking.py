"""The run format, the state readers and the log (benchmarks/tracking/)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import (SCHEMA_VERSION, CodeState, DataState, HashSplit, Item, LlmMode,  # noqa: E402
                      LlmState, Recorder, Recording, Run, RunLog, SchemaError, Split, code_state,
                      compare, database_state)

DSN = os.getenv("BIDSEYE_TEST_PG_DSN")


def _run(**changes) -> Run:
    values = {
        "component": "word_forms", "metrics": {"f1": 0.9}, "started": "2026-11-29T10:00:00+00:00",
        "finished": "2026-11-29T10:00:05+00:00", "items": 2, "items_ok": 1,
        "code": CodeState(commit="abc", dirty=True, changed=("a.py",), diff_sha256="d"),
        "data": DataState(path="benchmarks/x.jsonl", sha256="s", split=Split.VALIDATION, items=2),
        "llm": LlmState(LlmMode.REPLAYED, "gemini-2.5-flash", "p1", Recording("r.json", "h")),
        "switches": {"exact_search": True},
    }
    return Run(**{**values, **changes})


# ── Splits ────────────────────────────────────────────────────────────────────

def test_a_split_depends_only_on_the_id() -> None:
    split = HashSplit()
    ids = [f"q{n}" for n in range(2000)]
    before = {i: split.of(i) for i in ids}
    # More items, other order: the old ones keep their split.
    after = {i: split.of(i) for i in reversed(ids + ["new1", "new2"])}
    assert all(after[i] is before[i] for i in ids)
    # And a fresh HashSplit gives the same, so the split needs no stored list.
    assert all(HashSplit().of(i) is before[i] for i in ids)


def test_split_shares_are_roughly_kept() -> None:
    counts = Counter(HashSplit(60, 20, 20).of(f"item-{n}") for n in range(10_000))
    assert abs(counts[Split.DEV] / 10_000 - 0.6) < 0.03
    assert abs(counts[Split.TEST] / 10_000 - 0.2) < 0.03


def test_a_salt_gives_another_assignment() -> None:
    ids = [f"q{n}" for n in range(200)]
    assert [HashSplit().of(i) for i in ids] != [HashSplit(salt="phrases").of(i) for i in ids]


def test_shares_must_add_up() -> None:
    with pytest.raises(ValueError):
        HashSplit(50, 20, 20)


# ── Format ────────────────────────────────────────────────────────────────────

def test_a_run_survives_json() -> None:
    run = _run()
    assert Run.from_json(json.loads(json.dumps(run.to_json()))) == run
    plain = _run(llm=None, database=None)
    assert Run.from_json(json.loads(json.dumps(plain.to_json()))) == plain


def test_a_run_says_its_schema_version() -> None:
    assert _run().to_json()["schema_version"] == SCHEMA_VERSION
    with pytest.raises(SchemaError, match="schema version 0"):
        Run.from_json({**_run().to_json(), "schema_version": 0})


def test_a_broken_run_line_is_a_schema_error() -> None:
    data = _run().to_json()
    del data["code"]
    with pytest.raises(SchemaError):
        Run.from_json(data)
    with pytest.raises(SchemaError):
        Run.from_json({**_run().to_json(), "llm": {"mode": "guessed", "model": "x"}})


def test_run_ids_differ() -> None:
    assert len({_run().run_id for _ in range(100)}) == 100


# ── Log ───────────────────────────────────────────────────────────────────────

def test_the_log_keeps_runs_in_order_with_their_items(tmp_path) -> None:
    log = RunLog(tmp_path)
    first, second = _run(), _run(component="recall")
    log.append(first, [Item("a", True, "x", "x"), Item("b", False, ["d1"], ["d1", "d2"], score=0.5)])
    log.append(second, [])
    assert [r.run_id for r in log.runs()] == [first.run_id, second.run_id]
    assert [r.run_id for r in log.runs("recall")] == [second.run_id]
    assert log.items(first.run_id)[1] == Item("b", False, ["d1"], ["d1", "d2"], score=0.5)
    assert log.items(second.run_id) == []


def test_a_run_id_is_logged_once(tmp_path) -> None:
    log, run = RunLog(tmp_path), _run()
    log.append(run, [])
    with pytest.raises(FileExistsError):
        log.append(run, [])
    assert len(list(log.runs())) == 1


def test_an_empty_log_has_no_runs(tmp_path) -> None:
    assert list(RunLog(tmp_path).runs()) == []


# ── Code state ────────────────────────────────────────────────────────────────

def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_code_state_sees_changes_to_tracked_files_only(tmp_path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", "a.py")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-qm", "c")
    clean = code_state(tmp_path)
    assert not clean.dirty and clean.changed == () and clean.diff_sha256 is None
    (tmp_path / "notes.md").write_text("untracked\n")
    assert not code_state(tmp_path).dirty
    (tmp_path / "a.py").write_text("x = 2\n")
    first = code_state(tmp_path)
    assert first.dirty and first.changed == ("a.py",) and first.commit == clean.commit
    (tmp_path / "a.py").write_text("x = 3\n")
    assert code_state(tmp_path).diff_sha256 != first.diff_sha256


# ── Database state ────────────────────────────────────────────────────────────

@pytest.mark.skipif(not DSN, reason="BIDSEYE_TEST_PG_DSN not set")
def test_database_state_changes_with_a_new_snapshot() -> None:
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    schema = f"tracking_{uuid.uuid4().hex[:8]}"

    async def go():
        engine = create_async_engine(DSN)
        try:
            async with engine.begin() as conn:
                await conn.execute(text(f"CREATE SCHEMA {schema}"))
                await conn.execute(text(f"SET search_path TO {schema}"))
                await conn.execute(text(
                    "CREATE TABLE bids_datasets (id uuid PRIMARY KEY, accession_id text, "
                    "snapshot_tag text, files_indexed_at timestamptz)"))
                empty = await conn.run_sync(database_state)
                await conn.execute(text(
                    "INSERT INTO bids_datasets VALUES (gen_random_uuid(), 'ds000001', '1.0.0', "
                    "'2026-11-20T10:00:00Z'), (gen_random_uuid(), 'ds000002', NULL, NULL)"))
                before = await conn.run_sync(database_state)
                await conn.execute(text(
                    "UPDATE bids_datasets SET snapshot_tag = '1.0.1' WHERE accession_id = 'ds000001'"))
                after = await conn.run_sync(database_state)
                await conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
            return empty, before, after
        finally:
            await engine.dispose()

    empty, before, after = asyncio.run(go())
    assert empty.datasets == 0 and empty.last_indexed is None and empty.revision is None
    assert before.datasets == 2 and before.last_indexed.startswith("2026-11-20")
    assert after.fingerprint != before.fingerprint


# ── Comparison and recorder ───────────────────────────────────────────────────

def test_compare_lists_each_case_that_moved() -> None:
    before = [Item("a", True, 1, 1), Item("b", False, 0, 1), Item("c", True, 1, 1, score=0.9),
              Item("d", True, 1, 1), Item("e", True, 1, 1)]
    now = [Item("a", False, 0, 1), Item("b", True, 1, 1), Item("c", True, 1, 1, score=0.7),
           Item("d", False, 0, 2), Item("f", True, 1, 1)]
    got = compare(_run(), before, now)
    assert (got.broken, got.fixed, got.lower, got.new, got.gone, got.gold_changed) == (
        ("a",), ("b",), ("c",), ("f",), ("e",), ("d",))
    assert got.regressed and "broken 1: a" in got.summary()
    assert compare(_run(), [Item("c", False, score=0.9)], [Item("c", False, score=0.7)]).regressed
    assert not compare(_run(), [Item("c", False, score=0.7)], [Item("c", False, score=0.9)]).regressed
    moved = compare(_run(), [Item("c", True, ["x"], score=1.0)], [Item("c", True, ["y"], score=1.0)])
    assert moved.other_result == ("c",) and not moved.regressed
    assert not compare(None, before, now).regressed


def _recorder(tmp_path, gold, **kwargs) -> Recorder:
    if not (tmp_path / ".git").exists():
        _git(tmp_path, "init", "-q")
        _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q",
             "--allow-empty", "-m", "c")
    return Recorder("word_forms.lookup", data=gold, split=Split.DEV, splitter=HashSplit(100, 0, 0),
                    log=RunLog(tmp_path / "runs"), root=tmp_path, **kwargs)


def test_the_recorder_compares_with_the_last_logged_run(tmp_path) -> None:
    gold = tmp_path / "gold.yaml"
    gold.write_text("x\n")
    first = _recorder(tmp_path, gold, keep=True)
    assert first.select(["q1", "q2"], key=str) == ["q1", "q2"]
    first.add(Item("q1", True))
    first.add(Item("q2", False))
    one = first.finish({"ok": 0.5})
    assert one.logged and one.comparison.baseline is None
    assert one.run.data.path == "gold.yaml" and one.run.items_ok == 1

    second = _recorder(tmp_path, gold)            # not kept: the log keeps one run
    second.add(Item("q1", False))
    second.add(Item("q2", True))
    two = second.finish({"ok": 0.5})
    assert two.comparison.baseline.run_id == one.run.run_id
    assert (two.comparison.broken, two.comparison.fixed) == (("q1",), ("q2",))
    assert len(list(RunLog(tmp_path / "runs").runs())) == 1

    other = _recorder(tmp_path, gold, switches={"method": "stem"})   # other switches: no baseline
    other.add(Item("q1", False))
    assert other.finish({}).comparison.baseline is None


def test_the_recorder_refuses_an_id_twice(tmp_path) -> None:
    gold = tmp_path / "gold.yaml"
    gold.write_text("x\n")
    rec = _recorder(tmp_path, gold)
    rec.add(Item("q1", True))
    rec.add(Item("q1", False))
    with pytest.raises(ValueError, match="given twice"):
        rec.finish({})


def test_a_split_picks_cases_by_id() -> None:
    rec = Recorder("x", data=Path(__file__), split=Split.TEST, splitter=HashSplit(),
                   log=RunLog(Path("/nonexistent")))
    cases = [{"id": f"q{n}"} for n in range(200)]
    picked = rec.select(cases, key=lambda c: c["id"])
    assert picked and all(HashSplit().of(c["id"]) is Split.TEST for c in picked)
