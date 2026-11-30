"""
services/sources/dataset_columns.py
-----------------------------------
A dataset's own columns on bids_datasets: age range, subject count, labels.
Conditions and values are sqlglot expressions (see dataset_text.py).
"""

from __future__ import annotations

from sqlglot import exp

from services.sources.comparisons import RECORDED, compare


def recorded(*columns: str, alias: str = "d") -> exp.Condition:
    """The dataset has a value in one of *columns*."""
    return exp.or_(*(compare(exp.column(column, table=alias), RECORDED) for column in columns))


def value(column: str, default: exp.Expr, *, alias: str = "d") -> exp.Expr:
    """The dataset's value in *column*, *default* where it has none."""
    return exp.Coalesce(this=exp.column(column, table=alias), expressions=[default])
