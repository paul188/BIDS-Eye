"""SqlWriter: the grammar of the filter lines, written the way the model has always read it."""

from __future__ import annotations

import pytest

from preprocess import RAGField
from preprocess.sql_writer import SqlWriter

sql = SqlWriter(columns=["size_bytes"])


# ── EXISTS: one per table, from the fields' .stored ──────────────────────────

def test_fields_of_one_table_share_one_exists() -> None:
    fields = [RAGField.DATATYPE, RAGField.SUFFIX, RAGField.TASK]
    assert sql.exists(fields, "o2.task = 'rest'") == (
        "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id AND o2.task = 'rest')"
    )


def test_fields_of_different_tables_are_refused() -> None:
    # A diagnosis is a participant row, a task a file row: one EXISTS cannot hold both.
    with pytest.raises(ValueError, match="not stored in one table"):
        sql.exists([RAGField.DIAGNOSIS, RAGField.TASK], "true")


def test_dataset_row_columns_are_refused() -> None:
    # Authors are a column of bids_datasets d: an EXISTS over it would link d to itself.
    with pytest.raises(ValueError, match="columns of the dataset row"):
        sql.exists([RAGField.AUTHOR], "true")


def test_an_exists_needs_a_condition() -> None:
    with pytest.raises(ValueError, match="without a condition"):
        sql.exists([RAGField.TASK], None)


def test_scan_has_no_column() -> None:
    with pytest.raises(ValueError, match="no column"):
        _ = RAGField.SCAN.stored


# ── AND, OR, NOT ──────────────────────────────────────────────────────────────

def test_one_part_stays_bare_and_several_are_parenthesised() -> None:
    assert sql.any_of(["a"]) == "a"
    assert sql.any_of(["a", None, "", "b"]) == "(a OR b)"
    assert sql.all_of(["a", "b"]) == "(a AND b)"
    assert sql.any_of([None, ""]) is None and sql.all_of([]) is None


def test_widen_keeps_the_condition_without_a_fallback() -> None:
    assert sql.widen("a", None) == "a"
    assert sql.widen("a", "b", "c") == "(a OR b OR c)"


def test_negations() -> None:
    assert sql.negate("text_match('x', 'short')") == "NOT text_match('x', 'short')"
    assert sql.negate(None) is None
    assert sql.not_all_of(["a"]) == "NOT (a)"
    assert sql.not_all_of(["a", "b"]) == "NOT (a AND b)"
    assert sql.not_true("d.x && y") == "NOT COALESCE(d.x && y, false)"


# ── Values and comparisons ────────────────────────────────────────────────────

def test_values_are_quoted_as_sql_strings() -> None:
    assert sql.is_one_of("o.task", ["rest"]) == "o.task = 'rest'"
    assert sql.is_one_of("o.task", ["rest", "nback"]) == "o.task IN ('rest', 'nback')"
    assert sql.in_list("p.diagnosis", ["adhd"]) == "p.diagnosis IN ('adhd')"
    assert sql.overlaps("d.institutions", ["King's College"]) == (
        "d.institutions && ARRAY['King''s College']::text[]")
    assert sql.equals_any("sp.institution", ["A"]) == "sp.institution = ANY(ARRAY['A']::text[])"


def test_comparisons_take_numbers_and_known_operators() -> None:
    assert sql.compare(sql.column("size_bytes"), "<=", 10) == "d.size_bytes <= 10"
    with pytest.raises(ValueError):
        sql.compare("d.size_bytes", "; DROP", 1)


def test_columns_the_database_fills() -> None:
    assert sql.has("size_bytes") and not sql.has("study_longitudinal")


def test_contains_is_none_without_a_value() -> None:
    assert sql.contains("d.name", "  ") is None
    assert sql.contains("d.name", "ds_00") == r"d.name ILIKE '%ds\_00%'"


def test_ages_are_written_without_needless_decimals() -> None:
    assert sql.compare("p2.age", ">=", 18.0) == "p2.age >= 18"
    assert sql.compare("p2.age", "<", 0.5) == "p2.age < 0.5"


def test_bare_joins_and_groups() -> None:
    assert sql.conjunction(["a", None, "b"]) == "a AND b"
    assert sql.disjunction(["a"]) == "a"
    assert sql.group("a") == "(a)"
    assert sql.conjunction([]) is None


def test_null_and_inequality() -> None:
    assert sql.is_null("p3.sex") == "p3.sex IS NULL"
    assert sql.is_not_null("p2.age") == "p2.age IS NOT NULL"
    assert sql.not_equal("p3.sex", "F") == "p3.sex <> 'F'"


def test_participant_rows() -> None:
    assert sql.any_participant("p2.age IS NOT NULL", "p2") == (
        "EXISTS (SELECT 1 FROM bids_participants p2 WHERE p2.dataset_id = d.id AND p2.age IS NOT NULL)")
