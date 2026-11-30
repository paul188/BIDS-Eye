import asyncio
import contextlib

from sqlalchemy.exc import OperationalError

from services.stores import query_log
from services.stores.saved_sql import SavedSql


class _Session:
    """Keeps added rows; commit() fails like a dropped connection."""

    def __init__(self):
        self.added, self.rollbacks = [], 0

    def add(self, row):
        self.added.append(row)

    def begin_nested(self):
        return contextlib.nullcontext()

    async def commit(self):
        raise OperationalError("COMMIT", {}, Exception("connection reset"))

    async def rollback(self):
        self.rollbacks += 1


def test_a_failed_query_log_commit_rolls_back_and_the_search_answers():
    session = _Session()
    asyncio.run(query_log.record(session, "q", SavedSql(sql="SELECT 1"), 3, from_cache=False,
                                 relaxed=False, self_corrected=False, fallback=False))
    assert len(session.added) == 1 and session.rollbacks == 1
