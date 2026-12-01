"""Sidecar values (metadata_filters) are compiled, not written by the SQL model.

Gold requests "task fMRI with a TR below 1 s", "GE or Philips scanner" and
"fieldmaps whose sidecars contain EffectiveEchoSpacing" went to the SQL model
only for their sidecar filter (recording of 2026-11-30).
"""

from __future__ import annotations

import re

import pytest
from sqlglot import parse_one

from preprocess import MetadataFilter, QueryPlan, RAGField, ResolvedTerms, ScanRequirement
from services import asked
from services.schema.value_types import FIELD_STRENGTH, SidecarKey
from services.translate import participant_query_compiler as pqc
from services.translate.sql_rewriter import sql_rewrite_service

FMRI_LINE = ("EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id "
             "AND (o2.datatype = 'functional_mri' OR o2.suffix = 'fmri_bold'))")
EEG_LINE = "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id AND o2.datatype = 'electroencephalography')"


def _augmented(*lines: str) -> str:
    return ("[Resolved DB filters — copy each filter expression verbatim into the SQL WHERE clause]\n"
            + "\n".join(lines) + "\n\nFind datasets.")


def _scan(term: str, **codes) -> list:
    return [ResolvedTerms(field=RAGField(field), term_to_codes={term: found}) for field, found in codes.items()]


def _plan(*filters: MetadataFilter, scans=()) -> QueryPlan:
    return QueryPlan(natural_language_summary="demo", metadata_filters=list(filters),
                     scan_requirements=[ScanRequirement(scan_terms=[t]) for t in scans])


def _filter(key: str, operator: str, value=None) -> MetadataFilter:
    return MetadataFilter(json_field=key, operator=operator, value=value)


def _where(sql: str) -> str:
    return sql.split("WHERE", 1)[1]


def test_a_recording_setting_holds_for_the_files_of_that_recording() -> None:
    plan = _plan(_filter("RepetitionTime", "<", 1.0), scans=["fMRI"])
    resolved = _scan("fMRI", datatype=["functional_mri"], suffix=["fmri_bold"])
    sql = pqc.compile_plan(plan, resolved, _augmented(f'  scan "fMRI": {FMRI_LINE}')).sql
    assert sql is not None
    assert ("EXISTS(SELECT 1 FROM bids_objects AS sc WHERE sc.dataset_id = d.id AND "
            "(sc.datatype IN ('functional_mri') OR sc.suffix IN ('fmri_bold')) AND "
            "CAST(sc.other_entities ->> 'RepetitionTime' AS DOUBLE PRECISION) < 1)") in sql
    # The rewriter guards the cast, in the expression the sidecar index is built on.
    guarded = sql_rewrite_service._guard_json_number_casts(sql.replace("{{COLS}}", "d.id"))
    assert "CASE WHEN (sc.other_entities ->> 'RepetitionTime') ~" in guarded


@pytest.mark.parametrize("scans, resolved", [
    ((), []),                                                   # no recording asked for
    (("fMRI", "EEG"), _scan("fMRI", datatype=["functional_mri"])
     + _scan("EEG", datatype=["electroencephalography"])),      # two: which one?
    (("fMRI",), []),                                            # not resolved
])
def test_a_recording_setting_without_one_recording_is_declined(scans, resolved) -> None:
    # Field maps have short repetition times too: "TR below 1 s" on any file
    # would find nearly every dataset with field maps.
    plan = _plan(_filter("RepetitionTime", "<", 1.0), scans=scans)
    lines = [f'  scan "{t}": {FMRI_LINE}' for t in scans]
    result = pqc.compile_plan(plan, resolved, _augmented(*lines))
    assert result.sql is None
    assert result.reason == "sidecar RepetitionTime without one resolved recording"


def test_several_scanner_names_are_alternatives() -> None:
    plan = _plan(_filter("Manufacturer", "=", "GE"), _filter("Manufacturer", "=", "Philips"))
    sql = pqc.compile_plan(plan, []).sql
    assert _where(sql).strip().startswith(
        "EXISTS(SELECT 1 FROM bids_objects AS sc WHERE sc.dataset_id = d.id AND "
        "(sc.other_entities ->> 'Manufacturer' ILIKE '%GE%' OR "
        "sc.other_entities ->> 'Manufacturer' ILIKE '%Philips%'))")


def test_the_scanner_model_is_read_under_both_keys() -> None:
    sql = pqc.compile_plan(_plan(_filter("ManufacturerModelName", "=", "Prisma")), []).sql
    assert ("COALESCE(sc.other_entities ->> 'ManufacturersModelName', "
            "sc.other_entities ->> 'ManufacturerModelName') ILIKE '%Prisma%'") in sql


@pytest.mark.parametrize("operator, strengths", [
    ("=", [7.0]),
    (">=", [7.0, 9.4, 10.5, 11.7, 14.0]),
    (">", [9.4, 10.5, 11.7, 14.0]),
    ("<", [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 4.7]),
])
def test_a_field_strength_is_the_range_vendors_record_for_it(operator, strengths) -> None:
    sql = pqc.compile_plan(_plan(_filter("MagneticFieldStrength", operator, 7.0)), []).sql
    condition = parse_one(_where(sql).split("GROUP BY")[0], read="postgres")
    # The chips read the same nominal strengths back (services/asked.py).
    assert asked.field_strengths(condition) == strengths


def test_recorded_ranges_reach_halfway_to_the_neighbours() -> None:
    assert FIELD_STRENGTH.recorded_range(3.0) == (2.5, 3.5)
    assert FIELD_STRENGTH.recorded_range(7.0) == (5.85, 8.2)
    assert FIELD_STRENGTH.recorded_range(0.5) == (0.25, 0.75)
    assert FIELD_STRENGTH.recorded_range(2.89) is None


def test_bounds_with_room_between_them_hold_for_one_file_others_for_one_each() -> None:
    plan = _plan(_filter("SamplingFrequency", ">=", 200), _filter("SamplingFrequency", "<", 1000), scans=["EEG"])
    resolved = _scan("EEG", datatype=["electroencephalography"])
    sql = pqc.compile_plan(plan, resolved, _augmented(f'  scan "EEG": {EEG_LINE}')).sql
    assert sql.count("bids_objects AS sc") == 1
    # "below 1 T and at least 3 T": two scans, not one impossible file.
    plan = _plan(_filter("MagneticFieldStrength", "<", 1.0), _filter("MagneticFieldStrength", ">=", 3.0))
    assert pqc.compile_plan(plan, []).sql.count("bids_objects AS sc") == 2


@pytest.mark.parametrize("value", ["C11", "11C", "[11C]", "C-11"])
def test_a_radionuclide_matches_every_written_form(value) -> None:
    sql = pqc.compile_plan(_plan(_filter("TracerRadionuclide", "=", value)), []).sql
    assert "sc.other_entities ->> 'TracerRadionuclide' ~* '(c-?11|11c)'" in sql


def test_a_recorded_key_is_any_file_with_a_value() -> None:
    sql = pqc.compile_plan(_plan(_filter("EffectiveEchoSpacing", "exists")), []).sql
    assert "NULLIF(TRIM(uk.other_entities ->> 'EffectiveEchoSpacing'), '')" in sql
    sql = pqc.compile_plan(_plan(_filter("EffectiveEchoSpacing", "not_exists")), []).sql
    assert "WHERE NOT EXISTS(" in sql


@pytest.mark.parametrize("filters, reason", [
    ([_filter("SoftwareVersions", "!=", "vNavs")], "sidecar operator !="),
    ([_filter("PulseSequenceType", "=", "EPI")], "sidecar key PulseSequenceType not known"),
    ([_filter("Manufacturer", ">", 3.0)], "sidecar Manufacturer compared as a number"),
    ([_filter("MagneticFieldStrength", "=", "high")], "sidecar MagneticFieldStrength compared with a text"),
    ([_filter("MagneticFieldStrength", "=", 3.0), _filter("MagneticFieldStrength", ">", 1.0)],
     "sidecar MagneticFieldStrength both equal and bounded"),
    ([_filter("TracerRadionuclide", "=", "carbon")], "radionuclide not understood"),
])
def test_what_is_unclear_goes_to_the_sql_model(filters, reason) -> None:
    result = pqc.compile_plan(_plan(*filters), [])
    assert result.sql is None
    assert result.reason == reason


def test_sidecar_keys_are_found_in_any_spelling() -> None:
    assert SidecarKey.named("repetitiontime") is SidecarKey.REPETITION_TIME
    assert SidecarKey.named("ManufacturerModelName") is SidecarKey.SCANNER_MODEL
    assert SidecarKey.named("SliceTiming") is None
    assert asked.SCANNER_MODEL_KEYS == ("ManufacturersModelName", "ManufacturerModelName")


def test_the_keys_the_planner_is_told_are_the_ones_compiled() -> None:
    from preprocess.prompt import _SYSTEM_PROMPT
    section = _SYSTEM_PROMPT.split("### 2.2")[1].split("\n", 1)[1].split("## 3.")[0]
    named = {key for line in section.splitlines()
             for key in re.findall(r"^\s+([A-Z]\w+)(?:, ([A-Z]\w+))?\s", line) for key in key if key}
    assert named and all(SidecarKey.named(key) for key in named), named
