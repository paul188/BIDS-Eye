"""The search vectors' SQL is built from backend/vocabulary/text_sources.py.

Generating it must not change it: the migrations created the columns from
the strings the crawler held before (pinned below), and
tests/migrations/test_migrations_postgres.py compares them with a real
database. A deliberate change to the text sources needs a migration and new
pins here.
"""

from __future__ import annotations

from sqlalchemy import Text

import text_sources
from services.schema.tables import datasets

# SEARCH_VECTOR_EXPRESSION as the crawler wrote it out by hand until 2026-11-30,
# with the configurations of migrations 0006 (accents removed first) and 0007
# (stop words kept).
_SEARCH_TSV = (
    "setweight(to_tsvector('bidseye_english_all'::regconfig, "
    "translate(coalesce(name, '')::text, '/', ' ')), 'A') || "
    "setweight(to_tsvector('bidseye_english_all'::regconfig, translate("
    "coalesce(dx_status, '') || ' ' || coalesce(study_domain, '') || ' ' || "
    "coalesce(study_design, '') || ' ' || coalesce(description_text, '') || ' ' || "
    "coalesce(llm_conditions, ''), '/', ' ')), 'B') || "
    "setweight(to_tsvector('bidseye_english_all'::regconfig, "
    "translate(coalesce(llm_profile, ''), '/', ' ')), 'C') || "
    "setweight(to_tsvector('bidseye_english_all'::regconfig, "
    "translate(coalesce(readme_text, ''), '/', ' ')), 'D')"
)
_PAPER_PART = ("setweight(to_tsvector('bidseye_english_all'::regconfig, "
               "translate(coalesce(paper_text, ''), '/', ' ')), 'D')")


def _exact(expression: str) -> str:
    return expression.replace("'bidseye_english_all'::regconfig", "'bidseye_simple'::regconfig")


def test_search_vectors_unchanged():
    exact = text_sources.EXACT_CONFIG
    assert text_sources.vector_expression(text_sources.DATASET_TEXT) == _SEARCH_TSV
    assert text_sources.vector_expression(text_sources.DATASET_TEXT, exact) == _exact(_SEARCH_TSV)
    assert text_sources.paper_vector_expression() == f"{_SEARCH_TSV} || {_PAPER_PART}"
    assert text_sources.paper_vector_expression(exact) == _exact(f"{_SEARCH_TSV} || {_PAPER_PART}")


def test_crawler_uses_the_declaration():
    from remote import openneuro_metadata as meta, paper_store

    assert meta.SEARCH_VECTOR_EXPRESSION == _SEARCH_TSV
    assert meta.EXACT_SEARCH_VECTOR_EXPRESSION == _exact(_SEARCH_TSV)
    assert paper_store.PAPER_SEARCH_VECTOR_EXPRESSION == f"{_SEARCH_TSV} || {_PAPER_PART}"


def test_weights_run_from_high_to_low():
    """Same weights must be neighbours: vector_expression groups neighbours only."""
    for sources in (text_sources.DATASET_TEXT, text_sources.DATASET_TEXT + text_sources.PAPER_TEXT):
        weights = [source.weight for source in sources]
        assert weights == sorted(weights)
        assert set(weights) <= set("ABCD")


def test_text_columns_are_declared_on_the_backend():
    """Each source is a column of bids_datasets in services/schema/tables.py,
    and a VARCHAR one is marked so, because the SQL casts it."""
    for source in text_sources.DATASET_TEXT + text_sources.PAPER_TEXT:
        assert source.column in datasets.c, source.column
        is_text = isinstance(datasets.c[source.column].type, Text)
        assert source.varchar == (not is_text), source.column
