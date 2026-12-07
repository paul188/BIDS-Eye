import asyncio
from datetime import datetime, timezone

import pytest
from sqlalchemy.exc import OperationalError

from observability import request_log
from services.stores import query_log
from services.stores.saved_sql import SavedSql

_FINISHED = request_log.Finished(request_id="r1", started_at=datetime(2026, 11, 30, tzinfo=timezone.utc),
                                 status=200, duration_ms=12)


class _Session:
    """Keeps added rows; commit() fails like a dropped connection."""

    def __init__(self):
        self.added = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def add(self, row):
        self.added.append(row)

    async def commit(self):
        raise OperationalError("COMMIT", {}, Exception("connection reset"))


def _entry() -> query_log.Entry:
    entry = query_log.Entry()
    with entry.search("q"):
        entry.found(query_log.SearchFacts(SavedSql(sql="SELECT 1"), 3, from_cache=True, relaxed=False,
                                          self_corrected=False, fallback=False), shared=False)
    return entry


def test_a_failed_insert_is_logged_and_not_raised(monkeypatch, caplog):
    sessions = []
    monkeypatch.setattr(query_log, "_new_session", lambda: sessions.append(_Session()) or sessions[-1])
    with caplog.at_level("WARNING", logger=query_log.__name__):
        asyncio.run(query_log.write(_entry(), _FINISHED))
    assert len(sessions[0].added) == 1
    assert "query log: insert failed" in caplog.text


def test_the_row_takes_the_request_from_the_middleware():
    row = query_log.row_for(_entry(), _FINISHED)
    assert (row.request_id, row.status, row.duration_ms, row.asked_at) == (
        "r1", 200, 12, _FINISHED.started_at)
    assert (row.question, row.total, row.from_cache, row.error) == ("q", 3, True, None)


def test_an_error_leaves_its_class_and_no_facts():
    entry = query_log.Entry()
    with pytest.raises(KeyError), entry.search("q"):
        raise KeyError("secret")
    row = query_log.row_for(entry, _FINISHED)
    assert (row.error, row.payload, row.total, row.from_cache) == ("KeyError", None, None, False)


def test_a_request_that_never_reached_the_search_writes_nothing(monkeypatch):
    monkeypatch.setattr(query_log, "_new_session", lambda: pytest.fail("no session wanted"))
    assert query_log.row_for(query_log.Entry(), _FINISHED) is None
    asyncio.run(query_log.write(query_log.Entry(), _FINISHED))
