"""BIDS filename entities as scan terms (backend/vocabulary/words/bids_entities.py)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from vocabulary.words.bids_entities import entity_condition, file_ending_condition
from tests.filter_helpers import sql_of  # noqa: E402

MIGRATION = Path(__file__).resolve().parents[2] / "migrations" / "versions" / "0004_entity_indexes.py"


def test_an_entity_term_is_a_condition_on_the_files() -> None:
    assert sql_of(entity_condition("dir-AP")) == (
        "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id "
        "AND LOWER(o2.other_entities ->> 'direction') = 'ap')")
    assert "'acquisition') = 'highres'" in sql_of(entity_condition("acq-highres"))
    assert "'echo') = '2'" in sql_of(entity_condition("_echo-2"))
    assert "'hemisphere') = 'l'" in sql_of(entity_condition("hemi-L"))


@pytest.mark.parametrize("term", [
    "echo-planar", "part-time", "mt-something", "CE-MRI", "resting-state", "T1-weighted",
    "dir-AP scans", "sub-01", "task-rest", "dir-", "dir-A_P"])
def test_a_word_with_a_hyphen_is_not_an_entity(term: str) -> None:
    assert sql_of(entity_condition(term)) is None


def _migration():
    spec = importlib.util.spec_from_file_location("entity_indexes", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("entity", _migration().INDEXED_ENTITIES)
def test_the_condition_is_the_indexed_expression(entity: str) -> None:
    # PostgreSQL uses an expression index only for the expression it was built on.
    key = {"direction": "dir", "acquisition": "acq"}[entity]
    condition = sql_of(entity_condition(f"{key}-x"))
    written = re.search(r"LOWER\(o2\.other_entities ->> '(\w+)'\)", condition)
    assert written and written.group(1) == entity
    source = MIGRATION.read_text()
    assert "(LOWER(other_entities ->> '{entity}'), dataset_id)" in source


def _plan(**fields):
    from preprocess import PlanAnswer
    # query_family goes away with PR #48; until then the plan requires it.
    family = {"query_family": "scan_filter"} if "query_family" in PlanAnswer.model_fields else {}
    return PlanAnswer(**family, **fields)


def test_entity_scan_terms_get_a_filter_line_and_no_text_search() -> None:
    from preprocess import ScanRequirement
    from preprocess.resolve.augment import _build_augmented_question

    plan = _plan(natural_language_summary="Resting-state fMRI with dir-AP and dir-PA scans.",
                     scan_requirements=[ScanRequirement(scan_terms=["dir-AP"]),
                                        ScanRequirement(scan_terms=["dir-PA"])])
    augmented = _build_augmented_question(plan, {}, unresolved_terms={"scan": ["dir-AP", "dir-PA"]}).text
    assert ('  scan "dir-AP": EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id '
            "AND LOWER(o2.other_entities ->> 'direction') = 'ap')") in augmented
    assert "'direction') = 'pa')" in augmented
    assert "VOCABULARY MISS" not in augmented and "text_match('dir" not in augmented


def test_other_unknown_scan_terms_keep_their_text_search() -> None:
    from preprocess import ScanRequirement
    from preprocess.resolve.augment import _build_augmented_question

    plan = _plan(natural_language_summary="x",
                     scan_requirements=[ScanRequirement(scan_terms=["dir-AP", "eye tracking"])])
    augmented = _build_augmented_question(plan, {}, unresolved_terms={"scan": ["dir-AP", "eye tracking"]}).text
    assert "'direction') = 'ap')" in augmented
    assert "VOCABULARY MISS" in augmented and "'eye tracking'" in augmented
    assert "'dir-AP'" not in augmented.split("VOCABULARY MISS")[1]


# ── File-name endings ─────────────────────────────────────────────────────────

def test_a_file_name_ending_is_a_condition_on_the_paths() -> None:
    # Gold request qx11: as text it found none of the 3 datasets with such files.
    assert sql_of(file_ending_condition("_desc-preproc_bold.nii.gz")) == (
        "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id "
        "AND LOWER(RIGHT(o2.path, 25)) = '_desc-preproc_bold.nii.gz')")
    assert "= '_events.tsv'" in sql_of(file_ending_condition("_events.TSV"))


@pytest.mark.parametrize("term", [".nii.gz", "nii.gz files", "bold", "_desc-preproc_bold",
                                  "it's_bold.nii.gz", "50%_bold.nii.gz"])
def test_other_terms_are_not_file_endings(term: str) -> None:
    assert sql_of(file_ending_condition(term)) is None


def test_a_file_ending_passes_the_query_guard() -> None:
    from services.query_guard import check_static
    sql = ("SELECT d.id FROM bids_datasets d WHERE "
           + sql_of(file_ending_condition("_desc-preproc_bold.nii.gz")) + " GROUP BY d.id")
    assert check_static(sql) is None


def test_a_file_ending_scan_term_gets_a_filter_line_and_no_text_search() -> None:
    from preprocess import ScanRequirement
    from preprocess.resolve.augment import _build_augmented_question

    term = "_desc-preproc_bold.nii.gz"
    plan = _plan(natural_language_summary="Datasets with preprocessed BOLD files.",
                 scan_requirements=[ScanRequirement(scan_terms=[term])])
    augmented = _build_augmented_question(plan, {}, unresolved_terms={"scan": [term]}).text
    assert f"  scan \"{term}\": {sql_of(file_ending_condition(term))}" in augmented
    assert "VOCABULARY MISS" not in augmented


# ── File formats ──────────────────────────────────────────────────────────────

def test_a_file_format_is_a_condition_on_the_extension() -> None:
    # Live 2026-12-06: ".bvec ending" searched the word 'bvec' (10 of 169 datasets).
    from vocabulary.words.bids_entities import file_format_condition
    assert sql_of(file_format_condition(".bvec")) == (
        "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id "
        "AND o2.extension = '.bvec')")
    assert "o2.extension IN ('.nii.gz', '.nii')" in sql_of(file_format_condition("NIfTI files"))


def test_edf_counts_in_eeg_and_ieeg_files_only() -> None:
    # EyeLink eye trackers write .edf files too (ds002312).
    from vocabulary.words.bids_entities import file_format_condition
    assert sql_of(file_format_condition("EDF")).endswith(
        "AND o2.extension = '.edf' AND o2.datatype IN ('electroencephalography', 'intracranial_eeg'))")


def test_a_format_ending_and_entity_are_all_file_conditions() -> None:
    from vocabulary.words.bids_entities import file_condition
    assert "o2.extension = '.snirf'" in sql_of(file_condition("snirf files"))
    assert "= '_eeg.edf'" in sql_of(file_condition("_eeg.edf"))
    assert "'direction'" in sql_of(file_condition("dir-AP"))
    assert file_condition("EEG") is None and file_condition("resting state") is None


def test_a_file_format_scan_term_is_not_looked_up_and_gets_a_filter_line() -> None:
    from vocabulary.words.bids_entities import file_condition
    from preprocess import ScanRequirement, build_rag_requests
    from preprocess.resolve.augment import _build_augmented_question

    plan = _plan(natural_language_summary="Datasets with .bvec files and EEG.",
                 scan_requirements=[ScanRequirement(scan_terms=[".bvec", "_eeg.edf", "EEG"])])
    assert [r.terms for r in build_rag_requests(plan) if r.field is None] == [["EEG"]]
    augmented = _build_augmented_question(plan, {}, unresolved_terms={}).text
    assert f'  scan ".bvec": {sql_of(file_condition(".bvec"))}' in augmented
    assert f'  scan "_eeg.edf": {sql_of(file_condition("_eeg.edf"))}' in augmented


def test_an_excluded_file_format_gets_a_not_line() -> None:
    from preprocess import ScanRequirement
    from preprocess.resolve.augment import _build_augmented_question

    plan = _plan(natural_language_summary="EEG datasets without EDF files.",
                 scan_requirements=[ScanRequirement(scan_terms=["EDF files"], required=False)])
    augmented = _build_augmented_question(plan, {}, unresolved_terms={}).text
    assert "not scan \"EDF files\" (complete): NOT (EXISTS (SELECT 1 FROM bids_objects o2" in augmented
    assert "o2.extension = '.edf'" in augmented
