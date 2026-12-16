"""
services/catalogue_summary.py
-----------------------------
What the start page says the search covers: how many OpenNeuro datasets, and
when one of them was last read from OpenNeuro.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from services.schema.tables import datasets


@dataclass(frozen=True)
class CatalogueSummary:
    # OpenNeuro datasets, without those removed or deprecated there.
    datasets: int
    # The UTC day the crawler last indexed a dataset's files; None before the first crawl.
    last_updated: date | None


async def read(connection: AsyncConnection | AsyncSession) -> CatalogueSummary:
    """Counts bids_datasets, about 2,000 rows, so nothing is cached."""
    row = (await connection.execute(
        select(func.count().label("datasets"),
               func.max(datasets.c.files_indexed_at).label("last_indexed"))
        # A dataset from a local folder has no accession number.
        .where(datasets.c.accession_id.is_not(None), datasets.c.deprecated_reason.is_(None))
    )).mappings().one()
    last = row["last_indexed"]
    return CatalogueSummary(datasets=row["datasets"],
                            last_updated=last.astimezone(timezone.utc).date() if last else None)
