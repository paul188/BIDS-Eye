"""
services/sources/comparisons.py
-------------------------------
How a caller compares a column, without writing SQL: with a value ("female"),
a bound (AtLeast(18)), a word in a text (Contains), a set of values (OneOf), or whether it is recorded at all
(RECORDED) or not (NOT_RECORDED). compare() turns one into a condition on a column.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union

from sqlglot import exp

from services.sources.expressions import literal


@dataclass(frozen=True)
class AtLeast:
    value: float


@dataclass(frozen=True)
class AtMost:
    value: float


@dataclass(frozen=True)
class Above:
    value: float


@dataclass(frozen=True)
class Below:
    value: float


@dataclass(frozen=True)
class Contains:
    """A text that contains *word*, in any case."""
    word: str


@dataclass(frozen=True)
class OneOf:
    values: Tuple[Union[str, float], ...]


class _Recorded:
    """The column has a value, whatever it is."""

    def __repr__(self) -> str:
        return "RECORDED"


RECORDED = _Recorded()


class _NotRecorded:
    """The column is empty."""

    def __repr__(self) -> str:
        return "NOT_RECORDED"


NOT_RECORDED = _NotRecorded()

Comparison = Union[str, int, float, AtLeast, AtMost, Above, Below, Contains, OneOf, _Recorded, _NotRecorded]


def compare(column: exp.Expr, comparison: Comparison) -> exp.Condition:
    """The condition that *column* passes *comparison*."""
    if comparison is RECORDED:
        return exp.not_(column.is_(exp.null()))
    if comparison is NOT_RECORDED:
        return column.is_(exp.null())
    if isinstance(comparison, AtLeast):
        return exp.GTE(this=column, expression=literal(comparison.value))
    if isinstance(comparison, AtMost):
        return exp.LTE(this=column, expression=literal(comparison.value))
    if isinstance(comparison, Above):
        return exp.GT(this=column, expression=literal(comparison.value))
    if isinstance(comparison, Below):
        return exp.LT(this=column, expression=literal(comparison.value))
    if isinstance(comparison, Contains):
        return exp.ILike(this=column, expression=literal(f"%{comparison.word}%"))
    if isinstance(comparison, OneOf):
        return column.isin(*(literal(value) for value in comparison.values))
    if isinstance(comparison, (str, int, float)):
        return column.eq(literal(comparison))
    raise TypeError(f"not a comparison on a column: {comparison!r}")


def compare_columns(row: str, /, **comparisons: Comparison) -> exp.Condition:
    """row.column passes its comparison, for each column (AND):
    compare_columns("p", sex="female", age=AtLeast(18))."""
    if not comparisons:
        raise ValueError("compare_columns() needs at least one column")
    return exp.and_(*(compare(exp.column(column, table=row), comparison)
                      for column, comparison in comparisons.items()))
