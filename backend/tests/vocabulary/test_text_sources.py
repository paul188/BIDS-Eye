"""The search vectors' SQL is built from backend/vocabulary/text_search/text_sources.py.

Generating it must not change it: the migrations created the columns from
the strings the crawler held before (pinned below), and
tests/migrations/test_migrations_postgres.py compares them with a real
database. A deliberate change to the text sources needs a migration and new
pins here.
"""

from __future__ import annotations

from sqlalchemy import Text

from vocabulary.text_search import text_sources
from services.schema.tables import LABELS_IN_TEXT, datasets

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


def test_search_scopes():
    """tsquery.py labels a name-only word ":A" and a short-fields word ":AB"."""
    assert text_sources.NAME_WEIGHT == "A"
    assert text_sources.SHORT_WEIGHTS == "AB"
    short = text_sources.at_weights(text_sources.SHORT_WEIGHTS)
    assert all(source.short for source in short)
    assert "readme_text" not in text_sources.columns(short)


def test_card_names():
    assert text_sources.shown_as(text_sources.DATASET_TEXT) == (
        "title, labels, description, README summary or README")
    assert text_sources.shown_as(text_sources.at_weights("AB")) == (
        "title, labels, description or README summary")
    assert text_sources.shown_as(text_sources.at_weights("D")) == "README"
    assert text_sources.shown_as(()) == ""


def test_labels_in_text_are_text_sources():
    """tables.LABELS_IN_TEXT (uploader labels search_tsv also holds) names the
    sources a card calls labels."""
    labels = {s.column for s in text_sources.DATASET_TEXT if s.shown_as == "labels"}
    assert LABELS_IN_TEXT == labels


def test_embedded_texts():
    """The title and the LLM's README profile: short texts in standard terms."""
    assert text_sources.columns(text_sources.EMBEDDED_TEXT) == ("name", "llm_profile")
    assert text_sources.source_named("llm_profile").shown_as == "README summary"
