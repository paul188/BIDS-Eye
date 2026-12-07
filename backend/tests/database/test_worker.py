"""Database queries from a worker thread (database/worker.py): the database being
down or slow is WorkerDbError, a bug (wrong SQL, a missing column, a call from an
event loop) is raised as it is."""
from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager

import pytest
from sqlalchemy.exc import CompileError, DBAPIError, OperationalError

from database import worker as worker_db
from database.worker import OnEventLoopError, WorkerDbError


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


class FakeEngine:
    """connect() yields a marker instead of a connection."""

    @asynccontextmanager
    async def connect(self):
        yield "connection"


@pytest.fixture
def pooled(loop):
    return worker_db.PooledWorkerDb(FakeEngine(), loop)


def test_an_answer_comes_back(pooled) -> None:
    async def answer(connection):
        return [connection, 3, 4]
    assert pooled.run(answer, timeout=5) == ["connection", 3, 4]


def test_a_database_error_is_a_worker_db_error(pooled) -> None:
    async def fails(connection):
        raise OperationalError("SELECT", {}, Exception("connection reset"))
    with pytest.raises(WorkerDbError, match="connection reset"):
        pooled.run(fails, timeout=5)


def test_a_slow_database_is_a_worker_db_error(pooled) -> None:
    async def slow(connection):
        await asyncio.sleep(5)
    with pytest.raises(WorkerDbError, match=r"^TimeoutError: no answer within 0\.05 s$"):
        pooled.run(slow, timeout=0.05)


def test_installing_a_worker_db_is_logged(monkeypatch, loop, caplog) -> None:
    """Without the log line nobody would notice main.py not installing the pool."""
    monkeypatch.setattr(worker_db, "_current", worker_db.current())  # restored afterwards
    with caplog.at_level("INFO", logger="database.worker"):
        worker_db.install(worker_db.PooledWorkerDb(FakeEngine(), loop))
    assert "Worker threads reach the database through PooledWorkerDb" in caplog.text


def test_a_timed_out_query_is_cancelled_on_the_app_loop(loop) -> None:
    """After the caller gives up, the query does not keep running on the app's
    loop: it is cancelled and its connection goes back."""
    events: list[str] = []
    released = threading.Event()

    class Engine:
        @asynccontextmanager
        async def connect(self):
            try:
                yield "connection"
            finally:
                events.append("released")
                released.set()

    async def slow(connection):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    with pytest.raises(WorkerDbError):
        worker_db.PooledWorkerDb(Engine(), loop).run(slow, timeout=0.05)
    assert released.wait(timeout=2)
    assert events == ["cancelled", "released"]


def test_a_bug_is_raised_as_it_is(pooled) -> None:
    async def buggy(connection):
        raise TypeError("a bug")
    with pytest.raises(TypeError):
        pooled.run(buggy, timeout=5)


def _postgres_error(sqlstate: str) -> DBAPIError:
    """What SQLAlchemy raises for an asyncpg error: a plain DBAPIError whose
    .orig carries Postgres's SQLSTATE."""
    orig = Exception(f"postgres error {sqlstate}")
    orig.sqlstate = sqlstate  # type: ignore[attr-defined]
    return DBAPIError("SELECT", {}, orig)


@pytest.mark.parametrize("sqlstate", ["08003",   # connection does not exist
                                      "53300",   # too many connections
                                      "57014",   # cancelled by statement_timeout
                                      "57P01"])  # server shutting down
def test_an_outage_reported_by_postgres_is_a_worker_db_error(pooled, sqlstate) -> None:
    async def fails(connection):
        raise _postgres_error(sqlstate)
    with pytest.raises(WorkerDbError, match=sqlstate):
        pooled.run(fails, timeout=5)


@pytest.mark.parametrize("sqlstate", ["42703",   # undefined column (migration not run)
                                      "42P01",   # undefined table
                                      "42601",   # syntax error
                                      "22P02"])  # bad input value
def test_wrong_sql_is_a_bug_not_a_worker_db_error(pooled, sqlstate) -> None:
    async def fails(connection):
        raise _postgres_error(sqlstate)
    with pytest.raises(DBAPIError) as caught:
        pooled.run(fails, timeout=5)
    assert not isinstance(caught.value, WorkerDbError)


def test_a_sqlalchemy_error_outside_the_database_is_a_bug(pooled) -> None:
    async def fails(connection):
        raise CompileError("cannot compile")
    with pytest.raises(CompileError):
        pooled.run(fails, timeout=5)


@pytest.mark.parametrize("db", [worker_db.OwnConnectionWorkerDb(),
                                worker_db.PooledWorkerDb(engine=object(), loop=None)])
def test_a_call_on_an_event_loop_is_refused_before_it_can_block(db) -> None:
    async def fn(connection):
        pytest.fail("ran on the event loop")

    async def on_loop():
        return db.run(fn, timeout=5)

    with pytest.raises(OnEventLoopError):
        asyncio.run(on_loop())
    assert not issubclass(OnEventLoopError, WorkerDbError)  # a bug: callers must not skip it


def test_an_own_connection_to_an_unreachable_database_is_a_worker_db_error(monkeypatch) -> None:
    import db.db

    monkeypatch.setattr(db.db.engine, "url", "postgresql+asyncpg://x:y@127.0.0.1:1/none", raising=False)

    async def fn(connection):
        return 1
    with pytest.raises(WorkerDbError) as caught:
        worker_db.OwnConnectionWorkerDb().run(fn, timeout=5)
    assert isinstance(caught.value.__cause__, (OSError, OperationalError)), repr(caught.value.__cause__)


def _importing_db_raises(monkeypatch, exc: Exception) -> None:
    """The next `from db.db import ...` raises *exc*, as a module-level error would."""
    import importlib.abc
    import sys

    class Raises(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name == "db.db":
                raise exc
            return None

    monkeypatch.delitem(sys.modules, "db.db", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Raises(), *sys.meta_path])


def _missing_settings_error() -> Exception:
    from pydantic import BaseModel, ValidationError

    class Settings(BaseModel):
        METADATA_DB_NAME: str
    try:
        Settings()
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


async def _never_runs(connection):
    pytest.fail("ran without a database")


def test_missing_database_settings_are_a_worker_db_error(monkeypatch) -> None:
    _importing_db_raises(monkeypatch, _missing_settings_error())
    with pytest.raises(WorkerDbError, match="ValidationError"):
        worker_db.OwnConnectionWorkerDb().run(_never_runs, timeout=5)


def test_another_value_error_while_importing_db_is_a_bug(monkeypatch) -> None:
    _importing_db_raises(monkeypatch, ValueError("a bug at import time"))
    with pytest.raises(ValueError, match="a bug at import time") as caught:
        worker_db.OwnConnectionWorkerDb().run(_never_runs, timeout=5)
    assert not isinstance(caught.value, WorkerDbError)


def test_a_missing_asyncpg_driver_is_a_worker_db_error(monkeypatch) -> None:
    _importing_db_raises(monkeypatch, ModuleNotFoundError("No module named 'asyncpg'",
                                                          name="asyncpg"))
    with pytest.raises(WorkerDbError, match="asyncpg"):
        worker_db.OwnConnectionWorkerDb().run(_never_runs, timeout=5)


def test_another_missing_module_while_importing_db_is_a_bug(monkeypatch) -> None:
    _importing_db_raises(monkeypatch, ModuleNotFoundError("No module named 'db.renamed'",
                                                          name="db.renamed"))
    with pytest.raises(ModuleNotFoundError) as caught:
        worker_db.OwnConnectionWorkerDb().run(_never_runs, timeout=5)
    assert not isinstance(caught.value, WorkerDbError)


def test_entry_points_that_skip_startup_get_an_own_connection() -> None:
    """Benchmarks and one-off runs never call install(); they still reach the database."""
    pooled = worker_db.PooledWorkerDb(FakeEngine(), loop=None)
    worker_db.install(pooled)
    try:
        assert worker_db.current() is pooled
    finally:
        worker_db.reset()
    assert isinstance(worker_db.current(), worker_db.OwnConnectionWorkerDb)
