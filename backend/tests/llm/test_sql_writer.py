"""SqlWriter: the grammar of the filter lines as trees, rendered the way the model has always read it."""

from __future__ import annotations

import pytest
from sqlglot import exp

from services.schema.fields import CatalogueField
from preprocess.resolve.sql_writer import SqlWriter
from services.sources.query import written

sql = SqlWriter(columns=["size_bytes"])
TASK = sql.stored(CatalogueField.TASK)


def _written(condition) -> str:
    assert isinstance(condition, exp.Expr)
    return written(condition)


def _a(name: str) -> exp.Expr:
    return exp.column(name)


# ── EXISTS: one per table, from the fields' .stored ──────────────────────────

def test_fields_of_one_table_share_one_exists() -> None:
    fields = [CatalogueField.DATATYPE, CatalogueField.SUFFIX, CatalogueField.TASK]
    assert _written(sql.exists(fields, sql.is_one_of(TASK, ["rest"]))) == (
        "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id AND o2.task = 'rest')"
    )


def test_fields_of_different_tables_are_refused() -> None:
    # A diagnosis is a participant row, a task a file row: one EXISTS cannot hold both.
    with pytest.raises(ValueError, match="not stored in one table"):
        sql.exists([CatalogueField.DIAGNOSIS, CatalogueField.TASK], exp.true())


def test_dataset_row_columns_are_refused() -> None:
    # Authors are a column of bids_datasets d: an EXISTS over it would link d to itself.
    with pytest.raises(ValueError, match="columns of the dataset row"):
        sql.exists([CatalogueField.AUTHOR], exp.true())


def test_an_exists_needs_a_condition() -> None:
    with pytest.raises(ValueError, match="without a condition"):
        sql.exists([CatalogueField.TASK], None)


def test_sites_are_read_through_the_place_row() -> None:
    assert _written(sql.at_place(sql.is_one_of(sql.place("city"), ["Bonn"]))) == (
        "EXISTS (SELECT 1 FROM bids_dataset_sites s JOIN bids_site_places sp ON sp.name_raw = s.name_raw "
        "WHERE s.dataset_id = d.id AND sp.city = 'Bonn')")


# ── AND, OR, NOT ──────────────────────────────────────────────────────────────

def test_one_part_stays_bare_and_several_are_parenthesised() -> None:
    a, b = _a("a"), _a("b")
    assert sql.any_of([a]) is a
    assert _written(sql.any_of([a, None, b])) == "(a OR b)"
    assert _written(sql.all_of([a, b])) == "(a AND b)"
    assert sql.any_of([None]) is None and sql.all_of([]) is None


def test_a_part_in_two_conditions_stays_in_both() -> None:
    shared = sql.text(["bonn"])
    first, second = sql.any_of([shared, _a("a")]), sql.any_of([shared, _a("b")])
    assert _written(sql.all_of([first, second])) == (
        "((text_match('bonn') OR a) AND (text_match('bonn') OR b))")


def test_widen_keeps_the_condition_without_a_fallback() -> None:
    a = _a("a")
    assert sql.widen(a, None) is a
    assert _written(sql.widen(a, _a("b"), _a("c"))) == "(a OR b OR c)"


def test_negations() -> None:
    assert _written(sql.negate(sql.text(["x"], "short"))) == "NOT text_match('x', 'short')"
    assert sql.negate(None) is None
    assert _written(sql.not_all_of([_a("a")])) == "NOT (a)"
    assert _written(sql.not_all_of([_a("a"), _a("b")])) == "NOT (a AND b)"
    assert _written(sql.not_true(sql.overlaps(sql.column("x"), ["y"]))) == (
        "NOT COALESCE(d.x && CAST(ARRAY['y'] AS TEXT[]), FALSE)")


# ── Values and comparisons ────────────────────────────────────────────────────

def test_values_are_quoted_as_sql_strings() -> None:
    assert _written(sql.is_one_of(TASK, ["rest"])) == "o2.task = 'rest'"
    assert _written(sql.is_one_of(TASK, ["rest", "nback"])) == "o2.task IN ('rest', 'nback')"
    assert _written(sql.in_list(sql.stored(CatalogueField.DIAGNOSIS), ["adhd"])) == "p2.diagnosis IN ('adhd')"
    assert _written(sql.overlaps(sql.stored(CatalogueField.INSTITUTION), ["King's College"])) == (
        "d.institutions && CAST(ARRAY['King''s College'] AS TEXT[])")
    assert _written(sql.equals_any(sql.place("institution"), ["A"])) == (
        "sp.institution = ANY(CAST(ARRAY['A'] AS TEXT[]))")


def test_comparisons_take_numbers_and_known_operators() -> None:
    assert _written(sql.compare(sql.column("size_bytes"), "<=", 10)) == "d.size_bytes <= 10"
    with pytest.raises(ValueError):
        sql.compare(sql.column("size_bytes"), "; DROP", 1)


def test_columns_the_database_fills() -> None:
    assert sql.has("size_bytes") and not sql.has("study_longitudinal")


def test_contains_is_none_without_a_value() -> None:
    assert sql.contains(sql.column("name"), "  ") is None
    assert _written(sql.contains(sql.column("name"), "ds_00")) == r"d.name ILIKE '%ds\_00%'"


def test_text_search_is_a_text_match_call() -> None:
    assert _written(sql.text(["eye tracking"], "loose")) == "text_match('eye tracking', 'loose')"
    assert sql.text(["  "]) is None
    assert _written(sql.task_text(["working memory"])) == "text_match('working memory', 'short')"
