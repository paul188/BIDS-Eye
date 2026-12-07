"""file_codes.run against the real tables: the UPDATE must run on asyncpg and
touch only the datasets it is given."""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import text

from tests.postgres import needs_postgres, rolled_back

_CRAWLER = Path(__file__).resolve().parents[3] / "ingest" / "openneuro-crawler"
if str(_CRAWLER) not in sys.path:
    sys.path.insert(0, str(_CRAWLER))

from remote import file_codes as fc  # noqa: E402

_FILES = [("func", "bold", "rest"), ("ANAT", "T1w", None), ("eeg", "eeg", "notlisted_xyz"),
          ("anat", "MP2RAGE", None), ("anat", "mp2rage", None)]


@needs_postgres
def test_run_codes_the_given_datasets_only(migrated_database: str) -> None:
    async def work(conn):
        for accession in ("ds900011", "ds900012"):
            await conn.execute(text(
                "INSERT INTO bids_datasets (id, root_path, description, name, bids_version, "
                "dataset_type, source_type, accession_id) VALUES (gen_random_uuid(), :root, "
                "'{}', '', 'unknown', 'raw', 'openneuro', :acc)"),
                {"root": f"/test/{accession}", "acc": accession})
            for n, (datatype, suffix, task) in enumerate(_FILES):
                await conn.execute(text(
                    "INSERT INTO bids_objects (id, path, filename, suffix, datatype, task, "
                    "other_entities, is_remote, class_, dataset_id) SELECT gen_random_uuid(), "
                    ":path, :path, :suffix, :datatype, :task, '{}', false, 'BIDSFile', id "
                    "FROM bids_datasets WHERE accession_id = :acc"),
                    {"path": f"/test/{accession}/{n}", "suffix": suffix, "datatype": datatype,
                     "task": task, "acc": accession})
            await conn.execute(text(
                "INSERT INTO bids_participants (id, dataset_id, participant_id, diagnosis) "
                "SELECT gen_random_uuid(), id, 'sub-01', 'HC' FROM bids_datasets "
                "WHERE accession_id = :acc"), {"acc": accession})
        dry = await fc.run(conn, ["ds900011"])
        done = await fc.run(conn, ["ds900011"], apply=True)
        rows = await conn.execute(text(
            "SELECT d.accession_id, o.datatype, o.suffix, o.task FROM bids_objects o "
            "JOIN bids_datasets d ON d.id = o.dataset_id WHERE d.accession_id LIKE 'ds90001%' "
            "ORDER BY 1, o.datatype COLLATE \"C\", o.suffix COLLATE \"C\""))
        diagnoses = await conn.execute(text(
            "SELECT d.accession_id, p.diagnosis FROM bids_participants p "
            "JOIN bids_datasets d ON d.id = p.dataset_id WHERE d.accession_id LIKE 'ds90001%' "
            "ORDER BY 1"))
        return dry, done, [tuple(r) for r in rows.all()], [tuple(r) for r in diagnoses.all()]

    dry, done, files, diagnoses = rolled_back(migrated_database, work)
    # "mp2rage" already holds its code and is not counted; "MP2RAGE" is.
    assert dry == done == {"datatype": 5, "suffix": 3, "task": 1, "diagnosis": 1}
    assert files == [
        ("ds900011", "anatomical_mri", "mp2rage", None),
        ("ds900011", "anatomical_mri", "mp2rage", None),
        ("ds900011", "anatomical_mri", "t1_weighted_mri", None),
        ("ds900011", "electroencephalography", "eeg", "notlisted_xyz"),
        ("ds900011", "functional_mri", "fmri_bold", "resting_state"),
        ("ds900012", "ANAT", "T1w", None),
        ("ds900012", "anat", "MP2RAGE", None),
        ("ds900012", "anat", "mp2rage", None),
        ("ds900012", "eeg", "eeg", "notlisted_xyz"),
        ("ds900012", "func", "bold", "rest"),
    ]
    assert diagnoses == [("ds900011", "healthy_control"), ("ds900012", "HC")]
