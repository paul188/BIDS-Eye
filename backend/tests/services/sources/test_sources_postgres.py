"""Conditions of the source modules run alone on a real Postgres (query.datasets).

The datasets are those of the uncertain tier's venue tests, so a condition
run alone and the tier's use of it see the same rows. Skipped unless
BIDSEYE_TEST_PG_DSN names a scratch database (tests/postgres.py).
"""

from __future__ import annotations

import asyncio

from services.sources import dataset_text, participants, query
from services.sources.dataset_text import Match
from services.sources.values import RECORDED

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
    assert _found(participants.has_row(participants.where(sex="F"))) == {"sex_recorded_f"}
    assert _found(participants.has_row(participants.where(sex=RECORDED))) == {"sex_recorded_f", "sex_recorded_m"}
    either = participants.has_row(participants.where(sex="F")) | dataset_text.mentions(["women"], how=Match.WHOLE_WORDS)
    assert _found(either) == {"sex_recorded_f", "sex_recorded_m", "sex_text_women", "sex_text_mixed"}
