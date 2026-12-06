"""A publication date is a condition of the search.

"fMRI datasets published in the last 12 months" had no plan field: the
prompt said the SQL stage filters the date, but a compiled query (most of
them) never saw it, and the date was dropped.
"""

from __future__ import annotations

import pytest

from preprocess import PlanAnswer
from preprocess.resolve.augment import _build_augmented_question, _build_filters
from search_pipeline.compile import participant_query_compiler as pqc


def _search(**dates) -> tuple[str, str]:
    plan = PlanAnswer(natural_language_summary="fMRI datasets", **dates)
    augmented = _build_augmented_question(plan, {}, available_columns={"publish_date"}).text
    filters = _build_filters(plan, {}, available_columns={"publish_date"})
    return augmented, pqc.compile_plan(plan, {}, filters).sql


@pytest.mark.parametrize("dates, condition", [
    ({"published_within_months": 12}, "d.publish_date >= CURRENT_TIMESTAMP - INTERVAL '12 MONTH'"),
    ({"published_from_year": 2024}, "d.publish_date >= CAST('2024-01-01' AS DATE)"),
    ({"published_to_year": 2019}, "d.publish_date < CAST('2020-01-01' AS DATE)"),
    ({"published_from_year": 2021, "published_to_year": 2021},
     "d.publish_date >= CAST('2021-01-01' AS DATE) AND d.publish_date < CAST('2022-01-01' AS DATE)"),
])
def test_the_date_is_a_filter_line_and_compiled(dates, condition) -> None:
    augmented, sql = _search(**dates)
    assert f"  publish date: {condition}" in augmented
    assert sql is not None and f"WHERE {condition}" in sql


def test_without_the_column_there_is_no_date_line() -> None:
    plan = PlanAnswer(natural_language_summary="recent datasets", published_within_months=12)
    assert "publish date" not in _build_augmented_question(plan, {}, available_columns=set()).text


def test_the_planner_is_told_where_dates_go() -> None:
    from preprocess.understand.prompt import _SYSTEM_PROMPT
    assert "published_within_months" in _SYSTEM_PROMPT
    assert "the SQL stage filters" not in _SYSTEM_PROMPT
