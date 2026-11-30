"""Conditions of the source modules run alone on a real Postgres (query.datasets).

The datasets are those of the uncertain tier's venue tests, so a condition
run alone and the tier's use of it see the same rows. Skipped unless
BIDSEYE_TEST_PG_DSN names a scratch database (tests/postgres.py).
"""

from __future__ import annotations

import asyncio

from services.sources import dataset_text, participants, query
from services.sources.dataset_text import Match
from services.sources.comparisons import RECORDED, compare_columns

from tests.postgres import needs_postgres
from tests.services.uncertain.test_scanner_sex_venues_postgres import _run

pytestmark = needs_postgres


def _found(condition):
    async def check(session, ids):
        found = set(await query.datasets(session, condition))
        names = {key for key, dataset_id in ids.items() if dataset_id in found}
        assert await query.count(session, condition) == len(found)
        return names
    result = {}

    async def keep(session, ids):
        result["names"] = await check(session, ids)
    asyncio.run(_run(keep))
    return result["names"]


def test_mentions_reads_the_authors_text_not_the_profile():
    assert _found(dataset_text.mentions(["infant"])) == {"age_readme"}


def test_whole_words_as_written():
    assert _found(dataset_text.mentions(["women"], how=Match.WHOLE_WORDS)) == {
        "sex_recorded_m", "sex_text_women", "sex_text_mixed"}


def test_participant_rows_and_their_combination_with_text():
    assert _found(participants.has_row(compare_columns(participants.ROW, sex="F"))) == {"sex_recorded_f"}
    assert _found(participants.has_row(compare_columns(participants.ROW, sex=RECORDED))) == {"sex_recorded_f", "sex_recorded_m"}
    either = participants.has_row(compare_columns(participants.ROW, sex="F")) | dataset_text.mentions(["women"], how=Match.WHOLE_WORDS)
    assert _found(either) == {"sex_recorded_f", "sex_recorded_m", "sex_text_women", "sex_text_mixed"}



def test_the_group_label_match_runs():
    """A participants.tsv group column names the diagnosis ("PD"), in bids_participants.extra."""
    import uuid
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession
    from tests.postgres import fresh_schema, run_statements

    labelled, plain = uuid.uuid4(), uuid.uuid4()

    async def run():
        async with fresh_schema("labels") as engine:
            async with engine.begin() as conn:
                await run_statements(conn, """
                    CREATE TABLE bids_datasets (id UUID PRIMARY KEY);
                    CREATE TABLE bids_participants (dataset_id UUID, participant_id TEXT, extra JSON)""")
                for dataset_id, extra in ((labelled, '{"Group": " PD "}'), (plain, "null")):
                    await conn.execute(text("INSERT INTO bids_datasets VALUES (:id)"), {"id": dataset_id})
                    await conn.execute(text("INSERT INTO bids_participants VALUES (:id, 'sub-1', CAST(:e AS JSON))"),
                                       {"id": dataset_id, "e": extra})
            async with AsyncSession(engine) as session:
                condition = participants.has_row(participants.group_label_in("uk", ["group"], ["pd"]))
                return set(await query.datasets(session, condition))

    assert asyncio.run(run()) == {labelled}
