"""
database/worker.py
------------
Database access for code that runs in a worker thread.

The translation pipeline runs in asyncio.to_thread. The app's database engine
belongs to the event loop of the main thread: an asyncio connection cannot be
used from another thread or another loop. Code in the worker thread that needs
the database (word counts in services/fulltext/text_search.py, word forms in
services/fulltext/word_form_counts.py) asks the installed WorkerDb instead:

    PooledWorkerDb         sends the query to the app's event loop, which runs
                           it with the app's pooled engine; main.py installs
                           it at startup
    OwnConnectionWorkerDb  opens a short-lived connection in an event loop of
                           its own; the default, for entry points that skip
                           main.py (one-off containers, scripts, benchmarks)

When the database is down or too slow (refused or lost connection, timeout,
server shutting down, too many connections), run() raises WorkerDbError.
Callers catch only that and go on without the answer.

Everything else is raised as it is, because it is a bug: wrong SQL, a column
missing because a migration was not run, a call from an event loop
(OnEventLoopError). Those should be fixed, not skipped.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, TypeVar

from sqlalchemy.exc import DBAPIError, OperationalError

T = TypeVar("T")

# Takes an open connection (sqlalchemy AsyncConnection), returns the answer.
Query = Callable[[Any], Awaitable[T]]


class WorkerDbError(Exception):
    """The database is down or too slow to answer (not a bug)."""

    @classmethod
    def from_cause(cls, exc: BaseException) -> WorkerDbError:
        """Names *exc*'s class, then its message if it has one (timeouts have none)."""
        name = type(exc).__name__
        return cls(f"{name}: {exc}" if str(exc) else name)


class OnEventLoopError(Exception):
    """A bug: called from an event loop, where waiting would block it."""


# Always an outage: a refused connection (asyncpg raises ConnectionRefusedError,
# an OSError, unwrapped at connect); a timeout (asyncio's and concurrent's are
# separate classes before Python 3.11); the loop cancelling the task at shutdown.
_OUTAGES = (OSError, asyncio.TimeoutError,
            concurrent.futures.TimeoutError, concurrent.futures.CancelledError)

# Postgres error codes (SQLSTATE) whose first two characters mean an outage:
# 08 connection lost, 53 too many connections / out of resources, 57 query
# cancelled by a timeout or server shutting down, 58 server I/O error.
# Everything else (42 wrong SQL or missing column, 22 bad data, ...) is a bug.
_OUTAGE_SQLSTATE_CLASSES = {"08", "53", "57", "58"}


def _is_outage(exc: Exception) -> bool:
    if isinstance(exc, _OUTAGES):
        return True
    if not isinstance(exc, DBAPIError):
        return False  # CompileError, ArgumentError, ...: a bug in our code
    # asyncpg's errors reach SQLAlchemy as plain DBAPIError; the SQLSTATE is
    # on .orig. OperationalError is what other drivers raise for an outage.
    sqlstate = getattr(exc.orig, "sqlstate", None) or ""
    return (exc.connection_invalidated or isinstance(exc, OperationalError)
            or sqlstate[:2] in _OUTAGE_SQLSTATE_CLASSES)


class WorkerDb(ABC):
    """Runs one query for code in a worker thread and waits for the answer."""

    def run(self, query: Query[T], timeout: float) -> T:
        """*query(connection)*'s result, waiting at most *timeout* seconds."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._run(query, timeout)
        raise OnEventLoopError("a worker-thread query was called on an event loop")

    @abstractmethod
    def _run(self, query: Query[T], timeout: float) -> T:
        """Like run(); called only off any event loop."""


class PooledWorkerDb(WorkerDb):
    """Queries on *loop* (the app's, in another thread) with its *engine*."""

    def __init__(self, engine: Any, loop: asyncio.AbstractEventLoop) -> None:
        self._engine = engine
        self._loop = loop

    def _run(self, query: Query[T], timeout: float) -> T:
        async def with_connection() -> T:
            async with self._engine.connect() as connection:
                return await query(connection)

        future = asyncio.run_coroutine_threadsafe(with_connection(), self._loop)
        try:
            return future.result(timeout=timeout)
        except Exception as exc:
            future.cancel()
            if not _is_outage(exc):
                raise
            raise WorkerDbError.from_cause(exc) from exc


class OwnConnectionWorkerDb(WorkerDb):
    """Queries on a connection of its own, in a new event loop per query.

    Also raises WorkerDbError when the app's database settings cannot be
    loaded (a one-off container without METADATA_DB_*: importing db.db fails
    with pydantic's ValidationError) or the asyncpg driver is not installed.
    """

    def _run(self, query: Query[T], timeout: float) -> T:
        from pydantic import ValidationError
        try:
            from db.db import engine as app_engine
        # Only the settings' own error: any other ValueError while importing
        # db.db is a bug and is raised as it is.
        except ValidationError as exc:
            raise WorkerDbError.from_cause(exc) from exc
        # No asyncpg driver installed: db.db's create_async_engine imports it.
        # Any other missing module is a bug (a rename, a broken install).
        except ModuleNotFoundError as exc:
            if exc.name != "asyncpg":
                raise
            raise WorkerDbError.from_cause(exc) from exc
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        async def with_connection() -> T:
            # NullPool: the connection belongs to this short-lived event loop only.
            engine = create_async_engine(app_engine.url, poolclass=NullPool)
            try:
                async with engine.connect() as connection:
                    return await query(connection)
            finally:
                await engine.dispose()

        try:
            return asyncio.run(asyncio.wait_for(with_connection(), timeout))
        except Exception as exc:
            if not _is_outage(exc):
                raise
            raise WorkerDbError.from_cause(exc) from exc


_current: WorkerDb = OwnConnectionWorkerDb()


def install(db: WorkerDb) -> None:
    """Make *db* the one every worker-thread query uses (main.py at startup)."""
    global _current
    _current = db


def reset() -> None:
    """Back to a connection of its own per query (the state before startup)."""
    install(OwnConnectionWorkerDb())


def current() -> WorkerDb:
    return _current
