"""The filters of a search as trees (preprocess/filters.py)."""

from __future__ import annotations

import pytest
from sqlglot import exp

from vocabulary.conditions.cohort_count import is_placeholder
from preprocess import FilterKind, FilterLine
from preprocess.filters import UnreadableConditionError, all_of, any_of, read_sql
from services.sources.query import written
from search_pipeline.compile.prompt.examples import extract_resolved_codes
from tests.filter_helpers import line, lines, missed

SCAN = "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id AND o2.suffix = 'bold')"


@pytest.mark.parametrize("sql", [
    SCAN,
    "(EXISTS (SELECT 1 FROM bids_participants p2 WHERE p2.dataset_id = d.id AND p2.age IS NOT NULL) "
    "OR d.age_max >= 18)",
    "(d.species !~* '(human|homo sapiens)' AND text_match('macaque | monkey', 'short'))",
    "participants_with('diagnosis parkinsons_disease; age above 50') >= 40",
    "NOT (text_match('sleep') AND NOT text_match('dreams'))",
])
def test_a_condition_reads_as_it_was_written(sql) -> None:
    filter_line = line(FilterKind.SCAN, sql, "fMRI")
    assert isinstance(filter_line.condition, exp.Expr)
    assert filter_line.sql() == sql
    assert filter_line.render() == f'  scan "fMRI": {sql}'


def test_sql_that_cannot_be_read_is_refused() -> None:
    with pytest.raises(UnreadableConditionError):
        FilterLine(kind=FilterKind.SCAN, condition="EXISTS (", terms=["x"])


def test_lines_without_sql_carry_words() -> None:
    names = line(FilterKind.AUTHORS, "", "Smith", words=["Smith, J.", "Smith, John"])
    assert names.condition is None
    assert names.render() == "  author names (exact DB strings): Smith, J., Smith, John"
    nobody = line(FilterKind.NO_PARTICIPANT, words=["diagnosis 'epilepsy'", "age >= 60"])
    assert nobody.body() == "diagnosis 'epilepsy'; age >= 60"
    assert lines(names, nobody).conditions() == []


def test_alternatives_and_requirements_are_one_condition() -> None:
    assert written(any_of("text_match('a')")) == "text_match('a')"
    assert FilterLine(kind=FilterKind.DATASET_TEXT, condition=any_of(
        "text_match('a')", "text_match('b', 'also')")).sql() == "(text_match('a') OR text_match('b', 'also'))"
    both = all_of("d.size_bytes <= 10", "d.size_bytes >= 1")
    assert FilterLine(kind=FilterKind.DATASET_SIZE, condition=both).sql() == "d.size_bytes <= 10 AND d.size_bytes >= 1"


def test_a_vocabulary_miss_names_each_search_once() -> None:
    note = missed(("scan", "eye tracking", "text_match('eye tracking', 'loose')"),
                  ("task", "eye tracking", "text_match('eye tracking', 'loose')"),
                  ("scan", "it's", None))
    assert [written(s) for s in note.searches()] == ["text_match('eye tracking', 'loose')"]
    assert note.render().endswith("For free-text search use: text_match('eye tracking', 'loose')]")


def test_example_codes_come_from_the_conditions() -> None:
    filters = lines(line(FilterKind.SCAN, SCAN, "fMRI"),
                    line(FilterKind.NOT_SCAN, "NOT (EXISTS (SELECT 1 FROM bids_objects o2 WHERE "
                                              "o2.dataset_id = d.id AND o2.task IN ('rest', 'n_back')))", "rest"),
                    missed(("diagnosis", "moyamoya", "text_match('moyamoya', 'loose')")))
    codes = extract_resolved_codes(filters)
    assert codes == {"datatype": [], "task": ["rest", "n_back"], "diagnosis": [], "suffix": ["bold"]}


@pytest.mark.parametrize("sql, expected", [
    ("participants_with('age at_least 18') >= 5", True),
    ("patients_with('pd') >= 20", True),
    ("participants_with('age at_least 18') > 5", False),
    ("text_match('pd') >= 5", False),
    ("participants_with(d.x) >= 5", False),
])
def test_a_count_placeholder_is_known_by_its_shape(sql, expected) -> None:
    assert is_placeholder(read_sql(sql)) is expected
