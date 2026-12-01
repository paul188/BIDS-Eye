"""
services/sources/dataset_columns.py
-----------------------------------
A dataset's own columns on bids_datasets: age range, subject count, labels,
publication date.
Conditions and values are sqlglot expressions (see dataset_text.py).
"""

from __future__ import annotations

from typing import Optional

from sqlglot import exp

from services.schema.tables import datasets
from services.sources import query
from services.sources.comparisons import RECORDED, compare


def recorded(*columns: str, alias: str = "d") -> exp.Condition:
    """The dataset has a value in one of *columns*."""
    return exp.or_(*(compare(exp.column(column, table=alias), RECORDED) for column in columns))


def value(column: str, default: exp.Expr, *, alias: str = "d") -> exp.Expr:
    """The dataset's value in *column*, *default* where it has none."""
    return exp.Coalesce(this=exp.column(column, table=alias), expressions=[default])


def published(*, within_months: Optional[int] = None, from_year: Optional[int] = None,
              to_year: Optional[int] = None, alias: str = "d") -> Optional[exp.Condition]:
    """The dataset went public in the last *within_months* months, and in or
    after *from_year*, and in or before *to_year*; None when none is given."""
    column = exp.column(datasets.c.publish_date.name, table=alias)
    parts: list[exp.Expr] = []
    if within_months:
        since = exp.Sub(this=exp.CurrentTimestamp(),
                        expression=exp.Interval(this=exp.Literal.string(str(int(within_months))),
                                                unit=exp.var("MONTH")))
        parts.append(exp.GTE(this=column.copy(), expression=since))
    if from_year:
        parts.append(exp.GTE(this=column.copy(), expression=_new_year(int(from_year))))
    if to_year:
        parts.append(exp.LT(this=column.copy(), expression=_new_year(int(to_year) + 1)))
    return exp.and_(*parts) if parts else None


def published_text(*, within_months: Optional[int] = None, from_year: Optional[int] = None,
                   to_year: Optional[int] = None, alias: str = "d") -> Optional[str]:
    """published() as SQL text, for the filter lines."""
    condition = published(within_months=within_months, from_year=from_year, to_year=to_year, alias=alias)
    return query.sql(condition) if condition is not None else None


def _new_year(year: int) -> exp.Expr:
    return exp.cast(exp.Literal.string(f"{year:04d}-01-01"), exp.DataType.build("DATE"))
