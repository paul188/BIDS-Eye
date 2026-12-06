"""Sidecar keys come from the BIDS schema (services/schema/sidecar_fields.py).

Recording length, channel counts and the other ~60 settings datasets record
were in the sidecars all along (production 2026-12-02: RecordingDuration on
312 of 410 EEG datasets), but only a hand-made list of eleven keys could be
compared: "64-channel EEG" or "MEG recordings longer than 10 minutes" went to
the SQL model or to a README search for "long recordings".
"""

from __future__ import annotations

import pytest
from bidsschematools import schema

from preprocess import FilterKind, Filters, MetadataFilter, PlanAnswer, ScanRequirement
from preprocess.understand.prompt import _SYSTEM_PROMPT
from search_pipeline.present.chips import describe
from search_pipeline.present.values import Measured
from services.schema import sidecar_fields
from services.schema.value_types import SidecarValue
from services.sql_tree import Bounds
from search_pipeline.compile import participant_query_compiler as pqc
from tests.filter_helpers import line, lines
from search_pipeline.compile.sql_rewriter import sql_rewrite_service
from services.schema.fields import CatalogueField

EEG_LINE = "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id AND o2.datatype = 'electroencephalography')"
MEG_LINE = "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id AND o2.datatype = 'magnetoencephalography')"
FMRI_LINE = "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id AND o2.datatype = 'functional_mri')"


def _scans(**conditions: str) -> Filters:
    """Scan lines: term → condition."""
    return lines(*(line(FilterKind.SCAN, condition, term) for term, condition in conditions.items()))


def _compiled(scan: str, datatype: str, condition: str, *filters: MetadataFilter) -> str:
    plan = PlanAnswer(natural_language_summary="demo", metadata_filters=list(filters),
                     scan_requirements=[ScanRequirement(scan_terms=[scan])])
    resolved = {CatalogueField("datatype"): {scan: [datatype]}}
    sql = pqc.compile_plan(plan, resolved, _scans(**{scan: condition})).sql
    assert sql is not None
    return sql


def _without_scan(*filters: MetadataFilter):
    return pqc.compile_plan(PlanAnswer(natural_language_summary="demo", metadata_filters=list(filters)), {}).sql


def _filter(key: str, operator: str, value) -> MetadataFilter:
    return MetadataFilter(json_field=key, operator=operator, value=value)


def _chips(sql: str) -> set:
    sql = sql_rewrite_service._guard_json_number_casts(sql.replace("{{COLS}}", "d.id"))
    return {(chip.field, chip.label) for chip in describe(sql)}


# ── The registry ──────────────────────────────────────────────────────────────

def test_the_schema_decides_how_a_key_compares() -> None:
    assert sidecar_fields.field("RecordingDuration").value is SidecarValue.NUMBER
    assert sidecar_fields.field("recordingduration").unit == "s"        # any case
    assert sidecar_fields.field("ContinuousHeadLocalization").value is SidecarValue.FLAG
    assert sidecar_fields.field("MRAcquisitionType").value is SidecarValue.CHOICE
    assert sidecar_fields.field("PulseSequenceType").value is SidecarValue.TEXT
    # A field nobody reviewed is searchable as soon as the schema has it.
    assert sidecar_fields.field("NumberReceiveCoilActiveElements").value is SidecarValue.NUMBER


def test_reviewed_fields_are_no_search_criterion() -> None:
    for key in ("DeviceSerialNumber", "IntendedFor", "PhaseEncodingDirection", "InjectedRadioactivity"):
        assert sidecar_fields.field(key) is None


def test_every_reviewed_key_is_a_schema_field_or_added() -> None:
    names = {entry["name"] for entry in schema.load_schema().objects.metadata.values()}
    decided = sidecar_fields.review()
    added = set(decided["added"])
    for section in ("not_searched", "any_file", "unit_fixes"):
        listed = set(decided[section])
        assert listed <= names | added, sorted(listed - names - added)


def test_the_mri_slice_thickness_is_in_millimetres() -> None:
    # The schema's SliceThickness is the microscopy field (micrometres).
    assert sidecar_fields.field("SliceThickness").unit == "mm"


def test_a_name_with_several_schema_entries_keeps_its_unit() -> None:
    # EchoTime's main entry is "a number or a list"; the unit is in its field-map entry.
    assert sidecar_fields.field("EchoTime").unit == "s"


def test_the_special_keys_keep_their_handling() -> None:
    model = sidecar_fields.field("ManufacturerModelName")
    assert model.keys == ("ManufacturersModelName", "ManufacturerModelName")
    assert sidecar_fields.field("TracerRadionuclide").value is SidecarValue.RADIONUCLIDE


def test_the_prompt_lists_the_keys_datasets_record() -> None:
    assert "RecordingDuration: number in seconds" in _SYSTEM_PROMPT
    assert "MRAcquisitionType: one of '1D', '2D', '3D'" in _SYSTEM_PROMPT
    assert "{sidecar_keys}" not in _SYSTEM_PROMPT
    assert "DeviceSerialNumber" not in _SYSTEM_PROMPT


# ── Compiled conditions ───────────────────────────────────────────────────────

def test_a_64_channel_system_is_one_eeg_file_in_the_range() -> None:
    sql = _compiled("EEG", "electroencephalography", EEG_LINE,
                    _filter("EEGChannelCount", ">=", 62), _filter("EEGChannelCount", "<=", 66))
    assert sql.count("bids_objects sc") == 1
    assert ("CAST(sc.other_entities ->> 'EEGChannelCount' AS DOUBLE PRECISION) >= 62 AND "
            "CAST(sc.other_entities ->> 'EEGChannelCount' AS DOUBLE PRECISION) <= 66") in sql


def test_a_key_of_any_file_needs_no_recording() -> None:
    sql = _without_scan(_filter("RecordingDuration", ">", 3600))
    assert sql is not None and "CAST(sc.other_entities ->> 'RecordingDuration' AS DOUBLE PRECISION) > 3600" in sql


def test_a_key_of_one_kind_of_recording_needs_no_recording() -> None:
    # Only PET files record blood data.
    assert "LOWER(sc.other_entities ->> 'PlasmaAvail') = 'true'" in _without_scan(_filter("PlasmaAvail", "=", "true"))


def test_a_setting_of_several_kinds_waits_for_its_recording() -> None:
    # A short repetition time of field maps is no fast fMRI.
    assert _without_scan(_filter("RepetitionTime", "<", 1.0)) is None
    sql = _compiled("fMRI", "functional_mri", FMRI_LINE, _filter("RepetitionTime", "<", 1.0))
    assert "sc.datatype IN ('functional_mri') AND CAST(sc.other_entities ->> 'RepetitionTime'" in sql


@pytest.mark.parametrize("value", ["true", "yes", True, 1])
def test_a_flag_reads_true_in_every_spelling(value) -> None:
    sql = _without_scan(_filter("ContinuousHeadLocalization", "=", value))
    assert "LOWER(sc.other_entities ->> 'ContinuousHeadLocalization') = 'true'" in sql


def test_a_listed_value_is_equal_not_contained() -> None:
    sql = _compiled("fMRI", "functional_mri", FMRI_LINE, _filter("MRAcquisitionType", "=", "3D"))
    assert "LOWER(sc.other_entities ->> 'MRAcquisitionType') IN ('3d')" in sql


def test_a_key_that_is_no_criterion_declines_but_can_be_recorded() -> None:
    assert _without_scan(_filter("DeviceSerialNumber", "=", "1234")) is None
    assert "DeviceSerialNumber" in _without_scan(_filter("DeviceSerialNumber", "exists", None))


# ── Chips ─────────────────────────────────────────────────────────────────────

def test_the_chips_show_the_setting_in_its_unit() -> None:
    # Not tied to its recording: compared on any file, shown on its own.
    sql = _compiled("MEG", "magnetoencephalography", MEG_LINE, _filter("RecordingDuration", ">", 600))
    assert ("Recording duration", "> 10 min") in _chips(sql)
    sql = _compiled("EEG", "electroencephalography", EEG_LINE,
                    _filter("EEGChannelCount", ">=", 62), _filter("EEGChannelCount", "<=", 66))
    assert ("EEG channel count", "62–66") in _chips(sql)
    # Tied to its recording: the chip names it.
    sql = _compiled("fMRI", "functional_mri", FMRI_LINE, _filter("EchoTime", "<", 0.03))
    assert ("Echo time", "< 30 ms on fMRI") in _chips(sql)


def test_a_field_strength_chip_names_the_nominal_strength() -> None:
    assert ("Magnetic field strength", "1.5 T") in _chips(_without_scan(_filter("MagneticFieldStrength", "=", 1.5)))


@pytest.mark.parametrize("bounds, unit, label", [
    (Bounds(low=600, low_inclusive=False), "s", "> 10 min"),
    (Bounds(low=36000, low_inclusive=True), "s", "≥ 10 h"),
    (Bounds(high=0.03, high_inclusive=False), "s", "< 30 ms"),
    (Bounds(low=90, high=5400), "s", "1.5–90 min"),
    (Bounds(low=0.9, high=1.1), "s", "0.9–1.1 s"),
    (Bounds(low=1000, low_inclusive=True), "Hz", "≥ 1000 Hz"),
    (Bounds(low=2.5, high=2.5), "mm", "= 2.5 mm"),
    (Bounds(low=8, low_inclusive=True), "degree", "≥ 8°"),
    (Bounds(low=4, low_inclusive=True), "", "≥ 4"),
])
def test_a_measure_reads_in_its_unit(bounds, unit, label) -> None:
    assert Measured(bounds, unit=unit).format().text == label
