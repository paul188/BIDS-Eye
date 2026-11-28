"""
services/sources/search_index.py
--------------------------------
The stored full-text vectors: the dataset's own text, its labels and its
LLM-written profile, stemmed or in exact word forms, with or without its
papers (what each holds: services/fulltext/vectors.py).

They are indexed, so a search of the text itself (dataset_text.py) asks
them first for the candidates. Every search of them is written here, as
"d.search_tsv @@ to_tsquery('english', '…')", the form the readers of the
generated SQL know (services/fulltext/text_search.py).
"""

from __future__ import annotations

from typing import Optional

from sql_text import sql_string

from services.fulltext.vectors import EXACT_FTS_COLUMN, EXACT_TS_CONFIG, FTS_COLUMN, TS_CONFIG


def to_tsquery(value_sql: str, config: str = TS_CONFIG) -> str:
    """SQL: the tsquery *value_sql* (a literal, a column, a bind parameter) in *config*."""
    return f"to_tsquery('{config}', {value_sql})"


def tsquery(query: str, config: str = TS_CONFIG) -> str:
    """SQL: the tsquery string *query* in *config*."""
    return to_tsquery(sql_string(query), config)


def matches_tsquery(alias: str, tsquery_sql: str, column: str = FTS_COLUMN) -> str:
    """SQL: the vector *column* of the dataset row *alias* matches the tsquery SQL *tsquery_sql*."""
    return f"{alias}.{column} @@ {tsquery_sql}"


def matches(alias: str, query: str, column: str = FTS_COLUMN, config: str = TS_CONFIG) -> str:
    """SQL: the vector *column* of the dataset row *alias* matches the tsquery *query*."""
    return matches_tsquery(alias, tsquery(query, config), column)


def matches_in_forms(alias: str, query: str, column: str = FTS_COLUMN,
                     forms: Optional[str] = None, forms_column: str = EXACT_FTS_COLUMN) -> str:
    """SQL: *query* matches the stemmed vector *column*, and *forms*, the word
    forms that were asked for, the exact vector *forms_column*."""
    atom = matches(alias, query, column)
    if forms:
        atom = f"({atom} AND {matches(alias, forms, forms_column, EXACT_TS_CONFIG)})"
    return atom


def rank(alias: str, query: str, weights: str, normalization: int,
         column: str = FTS_COLUMN, config: str = TS_CONFIG) -> str:
    """SQL: ts_rank_cd of the vector *column* for *query*, 0 where it has none.
    *weights*: the array literal of the D, C, B and A weights."""
    return (f"COALESCE(ts_rank_cd('{weights}', {alias}.{column}, "
            f"{tsquery(query, config)}, {normalization}), 0)")
