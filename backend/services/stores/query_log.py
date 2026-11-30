"""
services/stores/query_log.py
----------------------------
One anonymous row in query_log for every search that ran, whatever it found
and whether or not INTERPRETATION_CACHE is on. Nothing here says who asked
(services/stores/search_history.py keeps that, only with consent).
"""
from __future__ import annotations

import logging

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from services.stores.saved_sql import SavedSql, pipeline_version

log = logging.getLogger(__name__)


async def record(session: AsyncSession, question: str, payload: SavedSql, total: int,
                 *, from_cache: bool, relaxed: bool, self_corrected: bool, fallback: bool) -> None:
    """Write one row to query_log for a search that was run. Always on.

    A database error is logged and the search answers anyway; anything else
    (a payload json cannot encode) is a bug and is raised.
    """
    from database.tables.query_log import QueryLog
    row = QueryLog(
        question=question, pipeline_version=pipeline_version(),
        payload=payload.to_json(), total=total,
        from_cache=from_cache, relaxed=relaxed, self_corrected=self_corrected, fallback=fallback,
    )
    try:
        # A savepoint keeps a failed insert from breaking the response; the
        # commit makes the row last (get_db never commits).
        async with session.begin_nested():
            session.add(row)
        await session.commit()
    except SQLAlchemyError:
        log.warning("query log: insert failed", exc_info=True)
        await session.rollback()  # a failed commit leaves the session unusable until then
