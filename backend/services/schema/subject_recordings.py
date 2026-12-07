"""
services/schema/subject_recordings.py
-------------------------------------
Fills bids_subject_recordings: what each participant was recorded with, one
row per dataset, subject, session and kind of recording.

    dataset_id  subject  session  datatype                suffix  task   runs  seconds
    …           01       02       electroencephalography  eeg     sleep  1     30612.0

A recording is one group of files with the same subject, session, datatype,
suffix, task, run, acquisition and desc: the .vhdr, .eeg, .vmrk and .json of
one EEG run, or the files of one CTF .ds folder, count once. A group of only
.json and .tsv files (events, channels, coordsystem) is no recording.

Its length is the largest RecordingDuration of its files (the sidecar value,
copied onto the data files). Values under MIN_SECONDS count as unknown: some
uploaders give the length of one epoch (1 s, 3 s) for epoched data. A row's
seconds is the sum of its recordings, or NULL when one of them has no known
length, so that a total never counts only part of the recordings.

refresh() runs after each crawl for the crawled datasets
(ingest/openneuro-crawler/post_crawl.py, step recordings). Once for all:

    python post_crawl.py --all --only recordings
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from sqlalchemy import text

from services.schema.tables import datasets, objects, subject_recordings

TABLE = subject_recordings.name

# A shorter RecordingDuration is the length of an epoch, not of a recording.
MIN_SECONDS = 10.0

# A group of files with only these extensions is no recording.
COMPANION_EXTENSIONS = (".json", ".tsv", ".tsv.gz")

_NUMBER = r"^\s*[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?\s*$"

_SCOPE = f" AND o.dataset_id IN (SELECT id FROM {datasets.name} WHERE accession_id = ANY(:accessions))"

# other_entities may be no JSON object (an array, null): the CASE gives NULL.
_ENTITIES = "CASE WHEN json_typeof(o.other_entities) = 'object' THEN o.other_entities END"

_RECORDINGS = (
    "SELECT o.dataset_id, o.subject, o.session, o.datatype, o.suffix, o.task, "
    f"max(CASE WHEN ({_ENTITIES} ->> 'RecordingDuration') ~ '{_NUMBER}' "
    f"THEN CAST({_ENTITIES} ->> 'RecordingDuration' AS DOUBLE PRECISION) END) AS seconds "
    f"FROM {objects.name} o WHERE o.subject IS NOT NULL{{scope}} "
    "GROUP BY o.dataset_id, o.subject, o.session, o.datatype, o.suffix, o.task, o.run, "
    f"COALESCE({_ENTITIES} ->> 'acquisition', {_ENTITIES} ->> 'acq'), {_ENTITIES} ->> 'desc' "
    "HAVING bool_or(o.extension IS NULL OR o.extension <> ALL(:companions))"
)

_INSERT = (
    f"INSERT INTO {TABLE} (dataset_id, subject, session, datatype, suffix, task, runs, seconds) "
    "SELECT dataset_id, subject, session, datatype, suffix, task, count(*), "
    "CASE WHEN count(*) FILTER (WHERE seconds >= :min_seconds) = count(*) THEN sum(seconds) END "
    f"FROM ({_RECORDINGS}) AS r "
    "GROUP BY dataset_id, subject, session, datatype, suffix, task"
)


async def available(conn: Any) -> bool:
    """True when migration 0011 has been applied to this database."""
    return bool((await conn.execute(text("SELECT to_regclass(:table) IS NOT NULL"), {"table": TABLE})).scalar())


async def refresh(conn: Any, accessions: Optional[Sequence[str]] = None) -> Dict[str, int]:
    """Rebuild the rows of *accessions* (all datasets when None). Caller commits.

    Readers see the old rows until the caller's transaction commits. All
    datasets read every file row, longer than the statement timeout of the
    database role, so the refresh lifts it for the caller's transaction.
    """
    if not await available(conn):
        return {"skipped": 1}
    await conn.execute(text("SET LOCAL statement_timeout = 0"))
    params: Dict[str, Any] = {"companions": list(COMPANION_EXTENSIONS), "min_seconds": MIN_SECONDS}
    if accessions is None:
        await conn.execute(text(f"DELETE FROM {TABLE}"))
        inserted = await conn.execute(text(_INSERT.format(scope="")), params)
    else:
        params["accessions"] = list(accessions)
        await conn.execute(text(
            f"DELETE FROM {TABLE} WHERE dataset_id IN "
            f"(SELECT id FROM {datasets.name} WHERE accession_id = ANY(:accessions))"), params)
        inserted = await conn.execute(text(_INSERT.format(scope=_SCOPE)), params)
    return {"rows": inserted.rowcount}
