"""A condition on one sidecar key reads bids_sidecar_values instead of the files.

Without it, "EEG recordings longer than an hour" parsed the JSON of all 2.7
million files: 13 to 32 seconds on production on 2026-12-02 for every key
without an expression index. The table has one row per distinct value of a
key in a dataset's (datatype, suffix, task); sql_rewriter._use_precomputed
puts it in place of bids_objects where that finds the same datasets
(services/schema/sidecar_values.py).
"""

from __future__ import annotations

import asyncio
import json
import uuid

import pytest
from sqlalchemy import text

from preprocess import MetadataFilter, PlanAnswer
from services.database_stats.database_stats import ValueCounts, database_stats
from services.schema import sidecar_fields, sidecar_values
from search_pipeline.compile import participant_query_compiler as pqc
from search_pipeline.compile.sql_rewriter import sql_rewrite_service
from tests.postgres import needs_postgres, rolled_back

STORED = {"RecordingDuration": 312, "PlasmaAvail": 17, "MRAcquisitionType": 600, "EEGChannelCount": 200,
          "TracerRadionuclide": 40, "PulseSequenceType": 300}


@pytest.fixture
def stored(monkeypatch):
    monkeypatch.setattr(database_stats, "values", ValueCounts({"key": dict(STORED)}))


def _query(condition: str, *, row: str = "sc") -> str:
    return ("SELECT d.id FROM bids_datasets AS d WHERE EXISTS (SELECT 1 FROM bids_objects AS sc "
            f"WHERE sc.dataset_id = d.id AND {condition.format(row=row)})")


def _executed(sql: str) -> str:
    return sql_rewrite_service._use_precomputed(sql_rewrite_service._guard_json_number_casts(sql))


GUARDED_NUMBER = "CAST(sc.other_entities ->> 'RecordingDuration' AS DOUBLE PRECISION) > 3600"

READS_THE_TABLE = [
    GUARDED_NUMBER,
    "LOWER(sc.other_entities ->> 'PlasmaAvail') = 'true'",
    "sc.datatype IN ('functional_mri') AND (LOWER(sc.other_entities ->> 'MRAcquisitionType') IN ('3d'))",
    "sc.other_entities ->> 'PulseSequenceType' ILIKE '%epi%'",
    "sc.other_entities ->> 'TracerRadionuclide' ~* '(c-?11|11c)'",
    "(sc.other_entities ->> 'EEGChannelCount' = '64' OR sc.other_entities ->> 'EEGChannelCount' = '128')",
    "sc.suffix = 'eeg' AND sc.task = 'rest' AND TRIM(sc.other_entities ->> 'PlasmaAvail') <> 'false'",
]

# Each could match a file without the key, or looks at more than the table has.
STAYS_ON_THE_FILES = [
    "COALESCE(sc.other_entities ->> 'PlasmaAvail', 'false') = 'false'",
    "sc.other_entities ->> 'PlasmaAvail' IS NULL",
    "NOT sc.other_entities ->> 'PlasmaAvail' = 'true'",
    "(sc.datatype = 'pet' OR sc.other_entities ->> 'PlasmaAvail' = 'true')",
    "CASE WHEN sc.other_entities ->> 'PlasmaAvail' = 'true' THEN 1 ELSE 0 END = 0",
    "sc.subject = '01' AND sc.other_entities ->> 'PlasmaAvail' = 'true'",
    "sc.other_entities ->> 'PlasmaAvail' = 'true' AND sc.other_entities ->> 'EEGChannelCount' = '64'",
    "sc.other_entities -> 'PlasmaAvail' IS NOT NULL",
    "sc.other_entities ->> 'DeviceSerialNumber' = '1234'",   # no search criterion: not stored
    "sc.other_entities ->> 'PlasmaAvail' IN (SELECT 'true')",
]


@pytest.mark.parametrize("condition", READS_THE_TABLE)
def test_a_condition_on_one_stored_key_reads_its_rows(stored, condition) -> None:
    sql = _executed(_query(condition))
    assert "FROM bids_sidecar_values AS sc WHERE sc.key = '" in sql
    assert "other_entities" not in sql and "bids_objects" not in sql


@pytest.mark.parametrize("condition", STAYS_ON_THE_FILES)
def test_a_condition_a_missing_value_could_meet_stays_on_the_files(stored, condition) -> None:
    assert "bids_sidecar_values" not in _executed(_query(condition))


def test_the_values_replace_the_lookups() -> None:
    database_stats.values = ValueCounts({"key": {"RecordingDuration": 1}})
    sql = _executed(_query(GUARDED_NUMBER))
    assert "sc.key = 'RecordingDuration' AND (sc.dataset_id = d.id AND CASE WHEN (sc.value) ~ " in sql
    assert "THEN CAST((sc.value) AS DOUBLE PRECISION) END > 3600" in sql


def test_an_in_list_without_alias_is_read_from_the_table_too(stored) -> None:
    sql = _executed("SELECT d.id FROM bids_datasets AS d WHERE d.id IN "
                    "(SELECT dataset_id FROM bids_objects WHERE other_entities ->> 'PlasmaAvail' = 'true')")
    assert ("(SELECT dataset_id FROM bids_sidecar_values AS bids_objects "
            "WHERE bids_objects.key = 'PlasmaAvail' AND (bids_objects.value = 'true'))") in sql


def test_a_key_without_stored_rows_stays_on_the_files(monkeypatch) -> None:
    # Before the first refresh, or a key added since: compared on the files.
    monkeypatch.setattr(database_stats, "values", ValueCounts())
    assert "bids_sidecar_values" not in _executed(_query(GUARDED_NUMBER))
    monkeypatch.setattr(database_stats, "values", ValueCounts({"key": {"PlasmaAvail": 17}}))
    assert "bids_sidecar_values" not in _executed(_query(GUARDED_NUMBER))


def test_compiled_recording_settings_read_the_table(stored) -> None:
    plan = PlanAnswer(natural_language_summary="demo", metadata_filters=[
        MetadataFilter(json_field="RecordingDuration", operator=">", value=3600),
        MetadataFilter(json_field="PlasmaAvail", operator="=", value="true")])
    sql = _executed(pqc.compile_plan(plan, {}).sql.replace("{{COLS}}", "d.id"))
    assert sql.count("FROM bids_sidecar_values AS sc WHERE sc.key = ") == 2


def test_the_table_holds_every_spelling_of_every_searchable_key() -> None:
    keys = sidecar_fields.stored_keys()
    assert {"RecordingDuration", "PlasmaAvail", "ManufacturersModelName", "ManufacturerModelName",
            "BodyPartExamined"} <= set(keys)
    assert "DeviceSerialNumber" not in keys and list(keys) == sorted(keys)


# ── On PostgreSQL: the same datasets either way ───────────────────────────────

_FILES = {
    "ds-a": [("electroencephalography", "eeg", "rest",
              {"RecordingDuration": 4000.5, "EEGChannelCount": 64, "PlasmaAvail": True}),
             ("electroencephalography", "eeg", "rest", {"RecordingDuration": 120})],
    "ds-b": [("electroencephalography", "eeg", "task", {"RecordingDuration": "n/a", "EEGChannelCount": "128"}),
             ("functional_mri", "bold", "rest", {"MRAcquisitionType": "3D", "PulseSequenceType": "Gradient Echo EPI"}),
             ("pet", "pet", None, {"PlasmaAvail": "False", "TracerRadionuclide": "[11C]"})],
    "ds-c": [("electroencephalography", "eeg", "rest", None),           # JSON null
             ("anat", "T1w", None, [1, 2]),
             ("electroencephalography", "eeg", "rest", {"RecordingDuration": None, "PlasmaAvail": None})],
}


async def _fill(conn) -> None:
    for accession, files in _FILES.items():
        dataset = uuid.uuid4()
        await conn.execute(text(
            "INSERT INTO bids_datasets (id, root_path, description, name, bids_version, dataset_type, "
            "source_type, accession_id) VALUES (:id, :root, '{}', :name, '1.9', 'raw', 'openneuro', :name)"),
            {"id": dataset, "root": f"/{accession}-{dataset}", "name": accession})
        for number, (datatype, suffix, task, sidecar) in enumerate(files):
            await conn.execute(text(
                "INSERT INTO bids_objects (id, path, filename, suffix, datatype, task, other_entities, "
                "is_remote, dataset_id, class_) VALUES (:id, :path, :file, :suffix, :datatype, :task, "
                "CAST(:sidecar AS json), false, :dataset, 'BIDSFile')"),
                {"id": uuid.uuid4(), "path": f"/{accession}-{dataset}/{number}", "file": str(number),
                 "suffix": suffix, "datatype": datatype, "task": task, "dataset": dataset,
                 "sidecar": json.dumps(sidecar)})


async def _accessions(conn, sql: str) -> list:
    rows = await conn.execute(text(f"SELECT accession_id FROM bids_datasets WHERE id IN ({sql}) ORDER BY 1"))
    return [row[0] for row in rows]


@needs_postgres
def test_the_table_finds_the_same_datasets_as_the_files(migrated_database: str, monkeypatch) -> None:
    async def work(conn):
        await _fill(conn)
        filled = await sidecar_values.refresh(conn)
        monkeypatch.setattr(database_stats, "values", await ValueCounts.read(conn, before=ValueCounts()))
        found = {}
        for condition in READS_THE_TABLE + STAYS_ON_THE_FILES[:5]:
            guarded = sql_rewrite_service._guard_json_number_casts(_query(condition))
            executed = sql_rewrite_service._use_precomputed(guarded)
            found[condition] = (await _accessions(conn, guarded), await _accessions(conn, executed))
        return filled, found

    filled, found = rolled_back(migrated_database, work)
    assert filled["values"] == 10          # 4 + 6 + none of ds-c
    for condition, (files, table) in found.items():
        assert files == table, condition
    assert found[GUARDED_NUMBER][0] == ["ds-a"]
    assert found[READS_THE_TABLE[1]][0] == ["ds-a"]                # JSON true and "False"
    assert found[READS_THE_TABLE[4]][0] == ["ds-b"]


@needs_postgres
def test_a_refresh_of_some_datasets_leaves_the_others(migrated_database: str) -> None:
    async def work(conn):
        await _fill(conn)
        await sidecar_values.refresh(conn)
        await conn.execute(text("DELETE FROM bids_objects WHERE dataset_id IN "
                                "(SELECT id FROM bids_datasets WHERE accession_id IN ('ds-a', 'ds-b'))"))
        await sidecar_values.refresh(conn, ["ds-a"])
        rows = await conn.execute(text(
            "SELECT d.accession_id, count(*) FROM bids_sidecar_values v JOIN bids_datasets d ON d.id = v.dataset_id "
            "GROUP BY 1 ORDER BY 1"))
        return dict(rows.all())

    assert rolled_back(migrated_database, work) == {"ds-b": 6}


def test_without_the_migration_the_refresh_does_nothing() -> None:
    class _Old:
        async def execute(self, statement, params=None):
            class _Result:
                def scalar(self):
                    return False
            return _Result()

    assert asyncio.run(sidecar_values.refresh(_Old())) == {"skipped": 1}
