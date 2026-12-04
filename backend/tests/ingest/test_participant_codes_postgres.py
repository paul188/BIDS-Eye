"""participant_codes.run against the real tables: a sex that BIDS-SQL kept in
extra because it is longer than the column gets its code there too."""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import text

from tests.postgres import needs_postgres, rolled_back

_CRAWLER = Path(__file__).resolve().parents[3] / "ingest" / "openneuro-crawler"
if str(_CRAWLER) not in sys.path:
    sys.path.insert(0, str(_CRAWLER))

from remote import participant_codes as ps  # noqa: E402

LONG = "A gender that is neither exclusively male or exclusively female"


@needs_postgres
def test_a_long_sex_kept_in_extra_is_coded_and_moved(migrated_database: str) -> None:
    async def work(conn):
        await conn.execute(text(
            "INSERT INTO bids_datasets (id, root_path, description, name, bids_version, "
            "dataset_type, source_type, accession_id) VALUES (gen_random_uuid(), '/test/ds900021', "
            "'{}', '', 'unknown', 'raw', 'openneuro', 'ds900021')"))
        for pid, sex, extra in [("sub-01", "Female", '{"Notes": "x"}'),
                                ("sub-02", None, '{"gender": "%s", "race": "Asian"}' % LONG),
                                ("sub-03", None, '{"race": "White"}')]:
            await conn.execute(text(
                "INSERT INTO bids_participants (id, dataset_id, participant_id, sex, extra) "
                "SELECT gen_random_uuid(), id, :pid, :sex, CAST(:extra AS json) FROM bids_datasets "
                "WHERE accession_id = 'ds900021'"), {"pid": pid, "sex": sex, "extra": extra})
        reports = await ps.run(conn, ["ds900021"], apply=True, fetch=lambda accession: None,
                               fields=[ps.SEX])
        rows = await conn.execute(text(
            "SELECT participant_id, sex, extra::text FROM bids_participants p "
            "JOIN bids_datasets d ON d.id = p.dataset_id WHERE d.accession_id = 'ds900021' "
            "ORDER BY 1"))
        return reports, [tuple(r) for r in rows.all()]

    reports, rows = rolled_back(migrated_database, work)
    assert sum(r["written"] for r in reports) == 2
    assert rows[0][:2] == ("sub-01", "female")
    assert rows[1][:2] == ("sub-02", "other_diverse")
    assert '"gender"' not in rows[1][2] and LONG in rows[1][2] and '"_sex_raw"' in rows[1][2]
    assert rows[2][:2] == ("sub-03", None)
