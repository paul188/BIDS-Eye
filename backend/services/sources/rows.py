"""
services/sources/rows.py
------------------------
The tables with rows that belong to one dataset through dataset_id: its
participants, files, derivatives, papers. A subquery over one of them for
the dataset row *alias* of the outer query; *row* is the alias of the
table's row inside it, which every condition passed in uses.

has_row() and value_of() are conditions (sqlglot expressions, see
dataset_text.py). The filter lines the model reads render them with
query.written().
"""

from __future__ import annotations

from typing import Optional

from sqlglot import exp


# ── Conditions ────────────────────────────────────────────────────────────────

def select_rows(table: str, what: exp.Expr, condition: Optional[exp.Expr] = None, *,
                row: str, alias: str = "d") -> exp.Select:
    """SELECT *what* over the dataset's rows of *table* for which *condition* holds."""
    link = exp.column("dataset_id", table=row).eq(exp.column("id", table=alias))
    # An AND joins the link's AND; anything else keeps its parentheses.
    parts = [] if condition is None else list(condition.flatten()) if isinstance(condition, exp.And) else [condition]
    return exp.select(what).from_(exp.table_(table, alias=row)).where(exp.and_(link, *parts))


def has_row(table: str, condition: Optional[exp.Expr] = None, *, row: str, alias: str = "d") -> exp.Exists:
    """The dataset has a row in *table* for which *condition* holds."""
    return exp.Exists(this=select_rows(table, exp.Literal.number(1), condition, row=row, alias=alias))


def value_of(table: str, what: exp.Expr, condition: Optional[exp.Expr] = None, *,
             row: str, alias: str = "d") -> exp.Subquery:
    """The one value *what* (an aggregate) over the dataset's rows of *table*."""
    return select_rows(table, what, condition, row=row, alias=alias).subquery()
