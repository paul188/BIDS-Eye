"""The parts of the backend that preprocessing uses.

The only place this package imports from backend/services and backend/contracts
(and from backend/vocabulary for stem_collisions). Each accessor raises ImportError
outside the backend (no services/ on the path), so the callers' fallbacks
work. fields() has no fallback: plan.py needs the field names when it is
imported. verify_codes() falls back by itself.
"""

from __future__ import annotations

from typing import Any


def fields():
    """backend/services/schema/fields: the catalogue's searchable fields and their columns."""
    from services.schema import fields
    return fields


def resolve_contract():
    """backend/contracts/resolve: what the resolve stage passes on (ScoredFilter)."""
    from contracts import resolve
    return resolve


def sidecar_fields():
    """backend/services/schema/sidecar_fields: the searchable sidecar keys."""
    from services.schema import sidecar_fields
    return sidecar_fields


def sources():
    """backend/services/sources: where the catalogue keeps each kind of data."""
    from services import sources
    from services.sources import comparisons, dataset_columns, file_metadata, grammar, participants, query, rows, sites  # noqa: F401  (loaded as attributes)
    return sources


def tsquery():
    """backend/services/fulltext/tsquery: full-text match counts of search terms."""
    from services.fulltext import tsquery
    return tsquery


def vectors():
    """backend/services/fulltext/vectors: the exact-search switch."""
    from services.fulltext import vectors
    return vectors


def word_form_counts():
    """backend/services/fulltext/word_form_counts: the catalogue's word forms."""
    from services.fulltext import word_form_counts
    return word_form_counts


def stem_collisions():
    """backend/vocabulary/stem_collisions: which colliding word forms a search keeps."""
    from vocabulary.text_search import stem_collisions
    return stem_collisions


def value_counts():
    """The coded values of the backend's catalogue and their dataset counts
    (database_stats.values, services/database_stats/database_stats.py)."""
    from services.database_stats.database_stats import database_stats
    return database_stats.values


def verify_codes(field: str, codes: list[str], retriever: Any = None) -> tuple[list[str], list[str]]:
    """(codes some dataset has, codes no dataset has) for vocabulary codes of *field*.

    Asks the backend's counts of coded values (database_stats.values) when they hold
    *field*. Elsewhere (scripts, benchmarks without the backend) the
    retriever's own database check answers, if it has a database URL. When
    neither can tell, every code counts as present, as before.
    """
    try:
        values = value_counts()
    except ImportError:  # outside the backend
        values = None
    if values is not None and values.has_field(field):
        present = [code for code in codes if values.dataset_count(field, code) > 0]
        return present, [code for code in codes if code not in present]
    if retriever is not None and hasattr(retriever, "db_verify_codes"):
        return retriever.db_verify_codes(field, codes)
    return list(codes), []
