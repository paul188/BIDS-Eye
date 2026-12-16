"""What the start page says the search covers (services/catalogue_summary.py)."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import text

from services import catalogue_summary
from services.catalogue_summary import CatalogueSummary
from tests.postgres import needs_postgres, rolled_back


async def _add(conn, accession_id, indexed=None, deprecated=None) -> None:
    await conn.execute(
        text("INSERT INTO bids_datasets (id, root_path, description, name, bids_version, dataset_type, "
             "source_type, accession_id, files_indexed_at, deprecated_reason) "
             "VALUES (:id, :path, '{}', 'x', '1.8.0', 'raw', 'openneuro', :accession, :indexed, :deprecated)"),
        {"id": uuid.uuid4(), "path": f"/{uuid.uuid4()}", "accession": accession_id,
         "indexed": indexed, "deprecated": deprecated})


@needs_postgres
def test_counts_openneuro_datasets_that_are_not_deprecated(migrated_database: str) -> None:
    async def work(conn):
        await _add(conn, "ds000001", datetime(2026, 12, 3, 12, tzinfo=timezone.utc))
        await _add(conn, "ds000002")   # indexed before the date was recorded
        await _add(conn, "ds000003", datetime(2026, 12, 9, tzinfo=timezone.utc), "Deleted on OpenNeuro")
        await _add(conn, None, datetime(2026, 12, 9, tzinfo=timezone.utc))   # a local folder
        return await catalogue_summary.read(conn)

    assert rolled_back(migrated_database, work) == CatalogueSummary(2, date(2026, 12, 3))


@needs_postgres
def test_the_day_is_the_utc_day(migrated_database: str) -> None:
    async def work(conn):
        await conn.execute(text("SET LOCAL TIME ZONE 'Asia/Tokyo'"))
        await _add(conn, "ds000001", datetime(2026, 12, 5, 1, tzinfo=timezone(timedelta(hours=9))))
        return await catalogue_summary.read(conn)

    assert rolled_back(migrated_database, work).last_updated == date(2026, 12, 4)


@needs_postgres
def test_an_empty_catalogue_has_no_date(migrated_database: str) -> None:
    assert rolled_back(migrated_database, catalogue_summary.read) == CatalogueSummary(0, None)
