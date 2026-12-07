"""services/indexing/readme_profile_runner.py against the migrated tables."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import text

from services.indexing import readme_profile_runner as runner
from services.schema import tables
from services.schema.check import MissingSchemaError
from tests.postgres import needs_postgres, rolled_back


class _Engine:
    """Hands the run the test's connection, whose changes are undone."""

    def __init__(self, conn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def connect(self) -> AsyncIterator:
        yield self.conn


@needs_postgres
def test_run_needs_the_migration(migrated_database: str) -> None:
    """Without bids_dataset_facts the run stops before it reads a dataset or calls a model."""
    async def work(conn):
        await conn.execute(text(f"DROP TABLE {tables.dataset_facts.name}"))
        with pytest.raises(MissingSchemaError, match=r"bids_dataset_facts\.dataset_id \(revision 0001\)"):
            await runner.run(_Engine(conn), codes=False)
        return True

    assert rolled_back(migrated_database, work)
