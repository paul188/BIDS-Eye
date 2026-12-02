"""
services/schema/sidecar_values.py
---------------------------------
Fills bids_sidecar_values: the sidecar values of the files, one row per
distinct (dataset, datatype, suffix, task, key, value), for the keys the
search compares (sidecar_fields.stored_keys()).

    dataset_id  datatype                suffix  task  key                value
    …           electroencephalography  eeg     rest  RecordingDuration  3605.2

A condition on one sidecar key then reads the rows of that key instead of
the JSON of all 2.7 million files (sql_rewriter._use_precomputed). value is
what `other_entities ->> key` gives for the file, so a condition on it holds
for the same files. JSON null values are left out: a condition on a missing
value is never rewritten.

refresh() runs after each crawl for the crawled datasets
(ingest/openneuro-crawler/post_crawl.py, step sidecar_values). After a change
of the searched keys (sidecar_fields.yaml, a new bidsschematools), refresh all
datasets once, or the table lacks the new keys:

    python post_crawl.py --all --only sidecar_values

The search uses the table only for keys it holds rows of
(database_stats.ValueCounts.sidecar_keys), so a key that was never filled is
compared on the files: slow, but right.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from sqlalchemy import text

from services.schema import sidecar_fields
from services.schema.tables import datasets, objects, sidecar_values

TABLE = sidecar_values.name

_SCOPE = f" AND o.dataset_id IN (SELECT id FROM {datasets.name} WHERE accession_id = ANY(:accessions))"

# json_each_text of a file whose other_entities is no JSON object would fail:
# the CASE gives it NULL, and json_each_text(NULL) no rows.
_INSERT = (
    f"INSERT INTO {TABLE} (dataset_id, datatype, suffix, task, key, value) "
    "SELECT DISTINCT o.dataset_id, o.datatype, o.suffix, o.task, e.key, e.value "
    f"FROM {objects.name} o CROSS JOIN LATERAL json_each_text("
    "CASE WHEN json_typeof(o.other_entities) = 'object' THEN o.other_entities END) AS e "
    "WHERE e.key = ANY(:keys) AND e.value IS NOT NULL"
)


async def available(conn: Any) -> bool:
    """True when migration 0010 has been applied to this database."""
    return bool((await conn.execute(text("SELECT to_regclass(:table) IS NOT NULL"), {"table": TABLE})).scalar())


async def refresh(conn: Any, accessions: Optional[Sequence[str]] = None) -> Dict[str, int]:
    """Rebuild the rows of *accessions* (all datasets when None). Caller commits.

    Readers see the old rows until the caller's transaction commits. All
    datasets take several minutes on production, longer than the statement
    timeout of the database role, so the refresh lifts it for the caller's
    transaction (SET LOCAL).
    """
    if not await available(conn):
        return {"skipped": 1}
    await conn.execute(text("SET LOCAL statement_timeout = 0"))
    params: Dict[str, Any] = {"keys": list(sidecar_fields.stored_keys())}
    if accessions is None:
        await conn.execute(text(f"DELETE FROM {TABLE}"))
        inserted = await conn.execute(text(_INSERT), params)
    else:
        params["accessions"] = list(accessions)
        await conn.execute(text(
            f"DELETE FROM {TABLE} WHERE dataset_id IN "
            f"(SELECT id FROM {datasets.name} WHERE accession_id = ANY(:accessions))"), params)
        inserted = await conn.execute(text(_INSERT + _SCOPE), params)
    return {"values": inserted.rowcount}
