"""
services/stores/query_log.py
----------------------------
One anonymous query_log row for every search request, whatever it found,
whether it failed, and whether or not SAVED_SQL is on. Nothing
here says who asked (services/stores/search_history.py keeps that, only with
consent).

Three parts fill a row:

- The search route marks itself as a search by asking for an Entry
  (EntryDep). Routes that do not ask for one write no row.
- The route fills the entry: the question, then what the search found
  (SearchFacts, returned by search_pipeline/retrieve/search.py with its answer), or
  the class of the error it raised.
- The request middleware (observability/request_log.py) hands write() the request's ID,
  start, status and duration once the answer is sent, so the row costs the
  user no time, and a search that failed still gets one.

The request ID is the one on the request's log lines, so a row leads to its
log lines and back. It names no one: the server makes a new one per request
unless the request brings a well-formed one of its own.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from observability import request_log
from services.stores.saved_sql import SavedSql, pipeline_version

log = logging.getLogger(__name__)

# Longest error class name kept (database/tables/query_log.py, error).
_ERROR_LENGTH = 64


@dataclass(frozen=True)
class SearchFacts:
    """What a finished search knows about itself, for its query_log row."""
    payload: SavedSql
    total: int
    from_cache: bool
    relaxed: bool
    self_corrected: bool
    fallback: bool


@dataclass
class Entry:
    """The query_log row of one search request, filled while it runs."""
    question: str | None = None
    facts: SearchFacts | None = None
    # Answered by another request's search for the same question
    # (search_pipeline/retrieve/search.py ask): that request has a row of its own.
    shared: bool = False
    error: str | None = None

    @contextmanager
    def search(self, question: str) -> Iterator[Entry]:
        """Around the search for *question*: notes the class of an error it
        raises (never its message), and raises it on."""
        self.question = question
        try:
            yield self
        except BaseException as exc:
            self.error = type(exc).__name__[:_ERROR_LENGTH]
            raise

    def found(self, facts: SearchFacts, *, shared: bool) -> None:
        self.facts, self.shared = facts, shared


async def entry_for(request: Request) -> Entry:
    """A new Entry, written to query_log once the request is done.

    async only so FastAPI runs it on the event loop: a plain def would go
    through the threadpool, a hop per request that can reorder concurrent
    requests (see deps.py github_id)."""
    entry = Entry()
    request_log.after_response(request.scope, partial(write, entry))
    return entry


# What the search route writes to mark itself: ``logged: EntryDep``.
EntryDep = Annotated[Entry, Depends(entry_for)]


def _new_session() -> AsyncSession:
    from db.db import async_session_maker
    return async_session_maker()


def row_for(entry: Entry, finished: request_log.Finished):
    """The QueryLog row of *entry*, or None for a request that never reached
    the search (its body was refused before the route filled the question)."""
    from database.tables.query_log import QueryLog
    if entry.question is None:
        return None
    facts = entry.facts
    return QueryLog(
        asked_at=finished.started_at,
        question=entry.question, pipeline_version=pipeline_version(),
        payload=facts.payload.to_json() if facts else None,
        total=facts.total if facts else None,
        from_cache=bool(facts and facts.from_cache),
        relaxed=bool(facts and facts.relaxed),
        self_corrected=bool(facts and facts.self_corrected),
        fallback=bool(facts and facts.fallback),
        shared=entry.shared, error=entry.error,
        request_id=finished.request_id, status=finished.status,
        duration_ms=finished.duration_ms,
    )


async def write(entry: Entry, finished: request_log.Finished) -> None:
    """Write *entry*'s row in a session of its own: the request's session is
    closed by now. A database error is logged; the user has the answer already.
    Anything else (a payload json cannot encode) is a bug and is raised, to be
    logged with its traceback by the middleware."""
    row = row_for(entry, finished)
    if row is None:
        return
    try:
        async with _new_session() as session:
            session.add(row)
            await session.commit()
    except SQLAlchemyError:
        log.warning("query log: insert failed", exc_info=True)
