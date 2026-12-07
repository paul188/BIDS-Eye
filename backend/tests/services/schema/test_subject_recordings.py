"""bids_subject_recordings: the recordings of each participant and their length.

"EEG datasets with particularly long recordings for each person" needs the
hours of each participant, added up over their recordings
(docs/plans/Recording inventory plan.md, step 2). The files of one recording
must count once, and a total must not count only part of the recordings
(services/schema/subject_recordings.py).
"""

from __future__ import annotations

import asyncio
import json
import uuid

from sqlalchemy import text

from services.schema import subject_recordings
from tests.postgres import needs_postgres, rolled_back

EEG = "electroencephalography"

# (subject, session, datatype, suffix, task, run, extension, other_entities)
_FILES = {
    "ds-a": [
        # sub-01, ses-1: run 1 is four files of one BrainVision recording,
        # run 2 two files; events and channels are no recording.
        ("01", "1", EEG, "eeg", "sleep", 1, ".vhdr", {"RecordingDuration": 3600}),
        ("01", "1", EEG, "eeg", "sleep", 1, ".eeg", {"RecordingDuration": 3600}),
        ("01", "1", EEG, "eeg", "sleep", 1, ".vmrk", {}),
        ("01", "1", EEG, "eeg", "sleep", 1, ".json", {"RecordingDuration": "3600"}),
        ("01", "1", EEG, "eeg", "sleep", 2, ".vhdr", {"RecordingDuration": 1800.5}),
        ("01", "1", EEG, "eeg", "sleep", 2, ".json", {"RecordingDuration": 1800.5}),
        ("01", "1", EEG, "events", "sleep", 1, ".tsv", {}),
        ("01", "1", EEG, "channels", "sleep", 1, ".tsv", {}),
        # sub-01, ses-2: two acquisitions of one run are two recordings.
        ("01", "2", EEG, "eeg", "sleep", None, ".edf", {"RecordingDuration": 600, "acquisition": "cap"}),
        ("01", "2", EEG, "eeg", "sleep", None, ".edf", {"RecordingDuration": 900, "acquisition": "ear"}),
        # sub-02: one run without a length, so no total.
        ("02", "1", EEG, "eeg", "sleep", 1, ".edf", {"RecordingDuration": 3600}),
        ("02", "1", EEG, "eeg", "sleep", 2, ".edf", {"RecordingDuration": "n/a"}),
        # A T1w: counted, without a length.
        ("02", "1", "anatomical_mri", "T1w", None, None, ".nii.gz", {}),
        # Not a participant's file.
        (None, None, None, "participants", None, None, ".tsv", {}),
    ],
    "ds-b": [
        # Epoched data: the length of one epoch, not of the recording.
        ("01", None, EEG, "eeg", "faces", 1, ".set", {"RecordingDuration": 1}),
        ("01", None, EEG, "eeg", "faces", 2, ".set", {"RecordingDuration": 1}),
        # other_entities that is no JSON object.
        ("02", None, EEG, "eeg", "faces", 1, ".set", [1, 2]),
        ("03", None, "magnetoencephalography", "meg", "rest", None, ".fif", None),
    ],
}

_ROWS = ("SELECT d.accession_id, r.subject, r.session, r.suffix, r.task, r.runs, r.seconds "
         "FROM bids_subject_recordings r JOIN bids_datasets d ON d.id = r.dataset_id")


async def _fill(conn) -> None:
    for accession, files in _FILES.items():
        dataset = uuid.uuid4()
        await conn.execute(text(
            "INSERT INTO bids_datasets (id, root_path, description, name, bids_version, dataset_type, "
            "source_type, accession_id) VALUES (:id, :root, '{}', :name, '1.9', 'raw', 'openneuro', :name)"),
            {"id": dataset, "root": f"/{accession}-{dataset}", "name": accession})
        for number, (subject, session, datatype, suffix, task, run, extension, entities) in enumerate(files):
            await conn.execute(text(
                "INSERT INTO bids_objects (id, path, filename, subject, session, run, suffix, datatype, task, "
                "extension, other_entities, is_remote, dataset_id, class_) VALUES (:id, :path, :file, :subject, "
                ":session, :run, :suffix, :datatype, :task, :extension, CAST(:entities AS json), false, "
                ":dataset, 'BIDSFile')"),
                {"id": uuid.uuid4(), "path": f"/{accession}-{dataset}/{number}", "file": str(number),
                 "subject": subject, "session": session, "run": run, "suffix": suffix, "datatype": datatype,
                 "task": task, "extension": extension, "entities": json.dumps(entities), "dataset": dataset})


@needs_postgres
def test_each_participant_has_their_recordings_and_their_length(migrated_database: str) -> None:
    async def work(conn):
        await _fill(conn)
        filled = await subject_recordings.refresh(conn)
        return filled, (await conn.execute(text(_ROWS))).all()

    filled, rows = rolled_back(migrated_database, work)
    assert filled == {"rows": 7}
    assert sorted((tuple(row) for row in rows), key=str) == [
        ("ds-a", "01", "1", "eeg", "sleep", 2, 5400.5),
        ("ds-a", "01", "2", "eeg", "sleep", 2, 1500.0),
        ("ds-a", "02", "1", "T1w", None, 1, None),
        ("ds-a", "02", "1", "eeg", "sleep", 2, None),
        ("ds-b", "01", None, "eeg", "faces", 2, None),
        ("ds-b", "02", None, "eeg", "faces", 1, None),
        ("ds-b", "03", None, "meg", "rest", 1, None),
    ]


@needs_postgres
def test_a_refresh_of_some_datasets_leaves_the_others(migrated_database: str) -> None:
    async def work(conn):
        await _fill(conn)
        await subject_recordings.refresh(conn)
        await conn.execute(text("DELETE FROM bids_objects WHERE dataset_id IN "
                                "(SELECT id FROM bids_datasets WHERE accession_id IN ('ds-a', 'ds-b'))"))
        await subject_recordings.refresh(conn, ["ds-a"])
        rows = await conn.execute(text(
            "SELECT d.accession_id, count(*) FROM bids_subject_recordings r "
            "JOIN bids_datasets d ON d.id = r.dataset_id GROUP BY 1 ORDER BY 1"))
        return dict(rows.all())

    assert rolled_back(migrated_database, work) == {"ds-b": 3}


def test_without_the_migration_the_refresh_does_nothing() -> None:
    class _Old:
        async def execute(self, statement, params=None):
            class _Result:
                def scalar(self):
                    return False
            return _Result()

    assert asyncio.run(subject_recordings.refresh(_Old())) == {"skipped": 1}
