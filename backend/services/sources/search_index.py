"""
services/sources/search_index.py
--------------------------------
The stored full-text vectors: the dataset's own text, its labels and its
LLM-written profile, stemmed or in exact word forms, with or without its
papers (what each holds: services/fulltext/vectors.py).

They are indexed, so a search of the text itself (dataset_text.py) asks
them first for the candidates.
"""

from __future__ import annotations

from typing import Optional

from sql_text import sql_string

from services.fulltext.vectors import EXACT_FTS_COLUMN, EXACT_TS_CONFIG, FTS_COLUMN, TS_CONFIG


def matches(alias: str, query: str, column: str = FTS_COLUMN, config: str = TS_CONFIG) -> str:
    """SQL: the vector *column* of the dataset row *alias* matches the tsquery *query*."""
    return f"{alias}.{column} @@ TO_TSQUERY('{config}', {sql_string(query)})"


def matches_in_forms(alias: str, query: str, column: str = FTS_COLUMN,
                     forms: Optional[str] = None, forms_column: str = EXACT_FTS_COLUMN) -> str:
    """SQL: *query* matches the stemmed vector *column*, and *forms*, the word
    forms that were asked for, the exact vector *forms_column*."""
    atom = matches(alias, query, column)
    if forms:
        atom = f"({atom} AND {matches(alias, forms, forms_column, EXACT_TS_CONFIG)})"
    return atom
