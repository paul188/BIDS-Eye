"""The SQL model gets example queries only with SQL_EXAMPLES=true.

With gemini-2.5-flash the examples did not help: the request itself with its
correct SQL scored as no examples, and the picks the search made scored lowest
(benchmarks/demand/sql_examples, 2026-12-02). They stay available for other
models, behind the switch.
"""
from __future__ import annotations

from types import SimpleNamespace

from preprocess import Filters

import pytest

import preprocess
from vocabulary.lookup import retriever
from config.settings import settings_obj
from services.database_stats.database_stats import database_stats
from search_pipeline.compile import text_to_sql
from search_pipeline.compile.prompt import example_families, examples
from tests.helpers import full_coverage

SQL = ("SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id "
       "AND o.subject IS NOT NULL WHERE d.license ILIKE '%CC0%' GROUP BY d.id")
EXAMPLE = {"question": "CC0 EEG data", "sql": SQL}


@pytest.fixture
def shown(monkeypatch) -> list:
    """The examples each SQL generation got."""
    database_stats.coverage = full_coverage(())
    plan = SimpleNamespace(natural_language_summary="CC0 datasets.", user_ordered=False, groups=[])
    augmented = SimpleNamespace(plan=plan, augmented_question="CC0 datasets",
                                scored_filters=[], resolved=[], filters=Filters())
    monkeypatch.setattr(preprocess, "run_pipeline", lambda *args, **kwargs: augmented)
    monkeypatch.setattr(retriever, "MetadataRetriever", lambda *args, **kwargs: None)
    monkeypatch.setattr(example_families, "plan_families", lambda plan: ["license"])
    monkeypatch.setattr(examples, "pick_examples", lambda *args, **kwargs: [EXAMPLE])
    calls: list = []

    def generate(question, examples=None, refs=False):
        calls.append(examples)
        return SQL

    monkeypatch.setattr(text_to_sql, "_generate_sql", generate)
    yield calls
    database_stats.coverage = full_coverage(())


def test_no_examples_by_default(shown, monkeypatch) -> None:
    monkeypatch.setattr(settings_obj.switches, "SQL_EXAMPLES", False)
    text_to_sql._run_local("CC0 datasets")
    assert shown == [[]]


def test_the_switch_brings_them_back(shown, monkeypatch) -> None:
    monkeypatch.setattr(settings_obj.switches, "SQL_EXAMPLES", True)
    text_to_sql._run_local("CC0 datasets")
    assert shown == [[EXAMPLE]]


def test_the_switch_is_off_unless_set() -> None:
    assert type(settings_obj.switches).model_fields["SQL_EXAMPLES"].default is False
