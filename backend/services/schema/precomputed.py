"""
services/schema/precomputed.py
------------------------------
The startup check that the precomputed per-dataset summaries of bids_objects
match the files:

  bids_dataset_facets       distinct (dataset, datatype, suffix, task)
  bids_datasets.n_subjects  number of distinct subjects

The search always reads these instead of the 2.7 million file rows
(sql_rewriter._use_precomputed, sources/file_metadata.py, uncertain/classify.py,
database_stats.ValueCounts). post_crawl.py refreshes them after each crawl
(ingest/openneuro-crawler/remote/dataset_facets.py). A dataset whose summary is
missing or out of date is not found by its data types or subject count, so
the check says which datasets those are and how to fix them. It does not stop
startup: every other dataset is still found.

The same comparison as dataset_facets.check(); about one second on production
on 2026-12-02 (1,726 datasets), thanks to the (dataset_id, datatype, suffix,
task) index.
"""

from __future__ import annotations

import logging

from sqlalchemy import Select, distinct, exists, func, select, union
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from services.schema.tables import dataset_facets, datasets, objects

log = logging.getLogger(__name__)

# How many accession ids the log names.
SHOWN = 5

FIX = "python -m remote.dataset_facets --refresh-all"


def stale_datasets() -> Select:
    """The accession ids of the datasets whose summary differs from their files, sorted."""
    facet_columns = [dataset_facets.c[name] for name in ("dataset_id", "datatype", "suffix", "task")]
    file_columns = [objects.c[name] for name in ("dataset_id", "datatype", "suffix", "task")]
    from_files = select(*file_columns).distinct()
    stored = select(*facet_columns)
    missing = from_files.except_(stored).subquery("missing")
    extra = stored.except_(from_files).subquery("extra")
    counted = (select(func.count(distinct(objects.c.subject)))
               .where(objects.c.dataset_id == datasets.c.id, objects.c.subject.is_not(None))
               .scalar_subquery())
    wrong_count = select(datasets.c.id).where(
        exists().where(objects.c.dataset_id == datasets.c.id),
        datasets.c.n_subjects.is_distinct_from(counted))
    stale = union(select(missing.c.dataset_id), select(extra.c.dataset_id), wrong_count).subquery("stale")
    return (select(datasets.c.accession_id)
            .where(datasets.c.id.in_(select(stale.c[0])))
            .order_by(datasets.c.accession_id))


async def check_precomputed(connection: AsyncConnection | AsyncSession) -> None:
    """Log an error naming the datasets whose summaries differ from their files.

    Runs in a savepoint: a database error is logged and leaves the caller's
    transaction usable.
    """
    try:
        async with connection.begin_nested():
            stale = (await connection.execute(stale_datasets())).scalars().all()
    except SQLAlchemyError as exc:
        log.warning("Checking the precomputed summaries failed (%s)", exc)
        return
    if stale:
        shown = ", ".join(str(accession) for accession in stale[:SHOWN])
        more = f" and {len(stale) - SHOWN} more" if len(stale) > SHOWN else ""
        log.error("%s or %s.%s out of date for %d dataset(s) (%s%s): the search misses them by "
                  "data type and subject count. Fix: %s", dataset_facets.name, datasets.name,
                  datasets.c.n_subjects.name, len(stale), shown, more, FIX)
