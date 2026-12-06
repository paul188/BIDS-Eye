"""query_log says who wrote the SQL, without the words of the question."""

from __future__ import annotations

import pytest

pytest.importorskip("sqlglot")

from routers.schemas import TextToSQLResult  # noqa: E402
from search_pipeline.compile import text_to_sql  # noqa: E402
from preprocess import FilterKind, FilterLine, Filters  # noqa: E402
from search_pipeline.compile.participant_query_compiler import compile_plan  # noqa: E402


@pytest.mark.parametrize("kind", [FilterKind.INSTITUTION, FilterKind.NOT_INSTITUTION, FilterKind.AUTHORS])
def test_a_declined_line_is_named_by_its_kind(kind):
    line = FilterLine(kind=kind, terms=["Secret Clinic"], condition="d.x")
    reason = compile_plan({"natural_language_summary": "x"}, [], Filters(entries=[line])).reason
    assert reason == f"filter line not supported: {kind.value}"
    assert "Secret" not in reason


def test_the_api_does_not_send_the_path():
    assert "sql_path" not in TextToSQLResult(sql="SELECT 1", sql_path="compiled").model_dump()


def test_a_keyword_search_says_so():
    assert text_to_sql.keyword_fallback("sleep and dreams", "").sql_path == "keyword"
