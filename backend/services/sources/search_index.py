"""
services/sources/search_index.py
--------------------------------
The stored full-text vectors: the dataset's own text, its labels and its
LLM-written profile, stemmed or in exact word forms, with or without its
papers (what each holds: services/fulltext/vectors.py).

They are indexed, so a search of the text itself (dataset_text.py) asks
them first for the candidates. Every search of them is built here, as
"d.search_tsv @@ to_tsquery('bidseye_english', '…')", the form the readers of the
generated SQL know (services/fulltext/text_search.py).

match() and the other expression functions build the condition; matches()
and the other string functions render the same expression, for the code
that still writes its queries as text.
"""

from __future__ import annotations

from typing import Optional

import sqlglot
from sqlglot import exp

from services.fulltext.vectors import EXACT_FTS_COLUMN, EXACT_TS_CONFIG, FTS_COLUMN, TS_CONFIG
from services.sources import query


# ── Conditions ────────────────────────────────────────────────────────────────

def tsquery_call(value: exp.Expr, config: str = TS_CONFIG) -> exp.Anonymous:
    """to_tsquery(*config*, *value*): *value* a literal, a column or a bind parameter."""
    return exp.Anonymous(this="to_tsquery", expressions=[exp.Literal.string(config), value])


def match(query_text: str, column: str = FTS_COLUMN, config: str = TS_CONFIG, *,
          alias: str = "d") -> exp.Condition:
    """The vector *column* of the dataset row *alias* matches the tsquery *query_text*."""
    return match_tsquery(tsquery_call(exp.Literal.string(query_text), config), column, alias=alias)


def match_tsquery(tsquery: exp.Expr, column: str = FTS_COLUMN, *, alias: str = "d") -> exp.Condition:
    """The vector *column* of the dataset row *alias* matches the tsquery expression *tsquery*."""
    return exp.MatchAgainst(this=tsquery, expressions=[exp.column(column, table=alias)])


def match_in_forms(query_text: str, column: str = FTS_COLUMN, forms: Optional[str] = None,
                   forms_column: str = EXACT_FTS_COLUMN, *, alias: str = "d") -> exp.Condition:
    """*query_text* matches the stemmed vector *column*, and *forms*, the word
    forms that were asked for, the exact vector *forms_column*."""
    found = match(query_text, column, alias=alias)
    if not forms:
        return found
    return exp.Paren(this=exp.and_(found, match(forms, forms_column, EXACT_TS_CONFIG, alias=alias)))


def rank_of(query_text: str, weights: str, normalization: int, column: str = FTS_COLUMN,
            config: str = TS_CONFIG, *, alias: str = "d") -> exp.Expression:
    """ts_rank_cd of the vector *column* for *query_text*, 0 where it has none.
    *weights*: the array literal of the D, C, B and A weights."""
    rank = exp.Anonymous(this="ts_rank_cd", expressions=[
        exp.Literal.string(weights), exp.column(column, table=alias),
        tsquery_call(exp.Literal.string(query_text), config), exp.Literal.number(normalization)])
    return exp.Coalesce(this=rank, expressions=[exp.Literal.number(0)])


# ── The same, as text ─────────────────────────────────────────────────────────

def to_tsquery(value_sql: str, config: str = TS_CONFIG) -> str:
    """SQL: the tsquery *value_sql* (a literal, a column, a bind parameter) in *config*.
    Passed through as written: sqlglot would write a bind parameter ":q" as "%(q)s",
    which SQLAlchemy's text() does not read."""
    return query.sql(tsquery_call(exp.var(value_sql), config))


def tsquery(query_text: str, config: str = TS_CONFIG) -> str:
    """SQL: the tsquery string *query_text* in *config*."""
    return query.sql(tsquery_call(exp.Literal.string(query_text), config))


def matches_tsquery(alias: str, tsquery_sql: str, column: str = FTS_COLUMN) -> str:
    """SQL: the vector *column* of the dataset row *alias* matches the tsquery SQL *tsquery_sql*."""
    return query.sql(match_tsquery(sqlglot.parse_one(tsquery_sql, read="postgres"), column, alias=alias))


def matches(alias: str, query_text: str, column: str = FTS_COLUMN, config: str = TS_CONFIG) -> str:
    """SQL: the vector *column* of the dataset row *alias* matches the tsquery *query_text*."""
    return query.sql(match(query_text, column, config, alias=alias))


def matches_in_forms(alias: str, query_text: str, column: str = FTS_COLUMN,
                     forms: Optional[str] = None, forms_column: str = EXACT_FTS_COLUMN) -> str:
    """SQL of match_in_forms."""
    return query.sql(match_in_forms(query_text, column, forms, forms_column, alias=alias))


def rank(alias: str, query_text: str, weights: str, normalization: int,
         column: str = FTS_COLUMN, config: str = TS_CONFIG) -> str:
    """SQL of rank_of."""
    return query.sql(rank_of(query_text, weights, normalization, column, config, alias=alias))
