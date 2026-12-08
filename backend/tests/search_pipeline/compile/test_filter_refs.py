"""The SQL model names filter lines, filter_line('F2'), instead of copying their SQL.

Switch FILTER_REFS (off unless set): the request shows each line with a
condition by name (preprocess/filters.py, Filters.render with refs), and the
rewriter's first step puts the conditions in (search_pipeline/compile/filter_refs.py).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import preprocess
from config.settings import settings_obj
from preprocess import FilterKind, Filters
from search_pipeline.compile import filter_refs, text_to_sql
from search_pipeline.compile.prompt import instructions, schema_ddl
from search_pipeline.compile.sql_rewriter import SqlRewriteService
from services.database_stats.database_stats import database_stats
from tests.filter_helpers import line, lines, missed
from tests.helpers import full_coverage
from vocabulary.lookup import retriever

SCAN = ("EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id "
        "AND o2.suffix IN ('t1_weighted_mri', 't2_weighted_mri') AND o2.datatype = 'anatomical_mri')")
DIAGNOSIS = ("(EXISTS (SELECT 1 FROM bids_participants p2 WHERE p2.dataset_id = d.id "
             "AND p2.diagnosis IN ('adhd')) OR text_match('adhd', 'short'))")
COUNT = "COUNT(DISTINCT o.subject) >= 50"

FILTERS = lines(
    line(FilterKind.SCAN, SCAN, "T1w"),
    line(FilterKind.AUTHORS, "", "Smith", words=["Smith, J."]),
    line(FilterKind.DIAGNOSIS, DIAGNOSIS, "ADHD", group=(1, 1)),
    line(FilterKind.SUBJECT_COUNT, COUNT),
    missed(("task", "juggling", "text_match('juggling')")),
)

HEAD = ("SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id "
        "AND o.subject IS NOT NULL WHERE ")
TAIL = " GROUP BY d.id HAVING "


def query(where: str, having: str) -> str:
    return f"{HEAD}{where}{TAIL}{having}"


# ── Names ────────────────────────────────────────────────────────────────────

def test_lines_with_a_condition_are_named_in_order() -> None:
    named = FILTERS.named()
    assert list(named) == ["F1", "F2", "F3"]
    assert [entry.kind for entry in named.values()] == [
        FilterKind.SCAN, FilterKind.DIAGNOSIS, FilterKind.SUBJECT_COUNT]


def test_the_request_shows_names_not_sql() -> None:
    text = FILTERS.render("ADHD datasets with T1w.", refs=True)
    assert "filter_line('F1')" in text and "filter_line('F2')" in text
    assert "HAVING filter_line('F3')" in text
    assert "p2.diagnosis" not in text and "o2.suffix" not in text
    # Lines without a condition keep their words; the notes stay as they were.
    assert "author names (exact DB strings): Smith, J." in text
    assert "VOCABULARY MISS" in text and "text_match('juggling')" in text


def test_a_scan_line_lists_its_codes() -> None:
    text = FILTERS.render("", refs=True)
    assert ("  F1 scan \"T1w\": filter_line('F1')  "
            "(codes: datatype 'anatomical_mri'; suffix 't1_weighted_mri', 't2_weighted_mri')") in text


def test_without_the_switch_the_request_is_as_before() -> None:
    text = FILTERS.render("ADHD datasets with T1w.")
    assert "filter_line" not in text
    assert f'  scan "T1w": {SCAN}' in text
    assert "copy each filter expression verbatim" in text


# ── Expansion ────────────────────────────────────────────────────────────────

def test_named_lines_give_the_same_query_as_exact_copies() -> None:
    service = SqlRewriteService()
    named = service.rewrite_generated_sql(
        query("filter_line('F1') AND filter_line('F2')", "filter_line('F3')"), FILTERS)
    copied = service.rewrite_generated_sql(query(f"({SCAN}) AND ({DIAGNOSIS})", f"({COUNT})"), FILTERS)
    assert named.sql == copied.sql
    assert "filter_line" not in named.sql


def test_names_inside_or_and_not_keep_their_place() -> None:
    expanded = filter_refs.expand("WHERE filter_line('F1') OR NOT filter_line('f2')", FILTERS)
    assert expanded.sql == f"WHERE ({SCAN}) OR NOT ({DIAGNOSIS})"
    assert expanded.used == ["F1", "F2"]
    assert expanded.unused == ["F3"]


@pytest.mark.parametrize("where, left", [
    ("filter_line('F1') AND filter_line('F9')", "WHERE ("),
    ("filter_line('F9') OR filter_line('F1')", "WHERE ("),
    ("filter_line('F1') AND NOT filter_line('F9')", "WHERE ("),
])
def test_an_unknown_name_is_taken_out(where, left) -> None:
    expanded = filter_refs.expand(query(where, "filter_line('F3')"), FILTERS)
    assert expanded.unknown == ["F9"]
    assert "filter_line" not in expanded.sql
    assert "o2.suffix IN ('t1_weighted_mri', 't2_weighted_mri')" in expanded.sql
    assert left in expanded.sql


def test_an_unknown_name_alone_leaves_no_where() -> None:
    expanded = filter_refs.expand(f"{HEAD}filter_line('F7') GROUP BY d.id", Filters())
    assert "WHERE" not in expanded.sql and "filter_line" not in expanded.sql


def test_a_copied_query_passes_unchanged() -> None:
    sql = query(f"({SCAN})", COUNT)
    assert filter_refs.expand(sql, FILTERS).sql == sql


# ── The prompt ───────────────────────────────────────────────────────────────

def test_the_rules_ask_for_names_only_with_refs() -> None:
    off, on = instructions.system_prompt("d.description_text"), instructions.system_prompt(
        "d.description_text", refs=True)
    assert "copy each filter expression VERBATIM" in off and "filter_line" not in off
    assert "filter_line('Fn')" in on and "VERBATIM into WHERE" not in on


def test_the_schema_names_the_institution_line_only_with_refs() -> None:
    columns = ["institutions"]
    assert "copy that line verbatim" in schema_ddl.build_schema_ddl(columns)
    with_refs = schema_ddl.build_schema_ddl(columns, refs=True)
    assert "copy that line verbatim" not in with_refs and "filter_line('Fn')" in with_refs


# ── The switch ───────────────────────────────────────────────────────────────

@pytest.fixture
def requests(monkeypatch) -> list:
    """(request text, refs) of each SQL generation."""
    database_stats.coverage = full_coverage(())
    plan = SimpleNamespace(natural_language_summary="ADHD datasets with T1w.", user_ordered=False, groups=[])
    augmented = SimpleNamespace(plan=plan, augmented_question=FILTERS.render(plan.natural_language_summary),
                                scored_filters=[], resolved=[], filters=FILTERS)
    monkeypatch.setattr(preprocess, "run_pipeline", lambda *args, **kwargs: augmented)
    monkeypatch.setattr(retriever, "MetadataRetriever", lambda *args, **kwargs: None)
    monkeypatch.setattr(text_to_sql, "_compile_plan",
                        lambda *args: SimpleNamespace(sql=None, reason="test"))
    calls: list = []

    def generate(question, examples=None, refs=False):
        calls.append((question, refs))
        return query("filter_line('F1') AND filter_line('F2')", "filter_line('F3')")

    monkeypatch.setattr(text_to_sql, "_generate_sql", generate)
    yield calls
    database_stats.coverage = full_coverage(())


def test_off_by_default() -> None:
    assert type(settings_obj.switches).model_fields["FILTER_REFS"].default is False


def test_the_switch_sends_names_and_the_result_has_conditions(requests, monkeypatch) -> None:
    monkeypatch.setattr(settings_obj.switches, "FILTER_REFS", True)
    result = text_to_sql._run_local("ADHD datasets with T1w")
    (question, refs), = requests
    assert refs and "filter_line('F1')" in question
    assert "filter_line" not in result.sql and "t1_weighted_mri" in result.sql


def test_without_the_switch_the_request_shows_sql(requests, monkeypatch) -> None:
    monkeypatch.setattr(settings_obj.switches, "FILTER_REFS", False)
    text_to_sql._run_local("ADHD datasets with T1w")
    (question, refs), = requests
    assert not refs and "filter_line" not in question and SCAN in question
