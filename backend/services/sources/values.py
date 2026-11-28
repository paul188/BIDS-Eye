"""
services/sources/values.py
--------------------------
What a caller asks of a column, without writing SQL: a value ("female"),
a bound (AtLeast(18)), a set of values (OneOf), or that it is recorded at all
(RECORDED) or not (NOT_RECORDED). compare() turns one into a condition on a column.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union

from sqlglot import exp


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

Wanted = Union[str, int, float, AtLeast, AtMost, Above, Below, OneOf, _Recorded, _NotRecorded]


def literal(value: Union[str, int, float]) -> exp.Expr:
    """A value as a SQL literal: a string quoted, a whole number without ".0"."""
    if isinstance(value, str):
        return exp.Literal.string(value)
    return exp.Literal.number(int(value) if float(value).is_integer() else value)


def compare(column: exp.Column, wanted: Wanted) -> exp.Condition:
    """The condition that *column* is what *wanted* says."""
    if wanted is RECORDED:
        return exp.not_(column.is_(exp.null()))
    if wanted is NOT_RECORDED:
        return column.is_(exp.null())
    if isinstance(wanted, AtLeast):
        return exp.GTE(this=column, expression=literal(wanted.value))
    if isinstance(wanted, AtMost):
        return exp.LTE(this=column, expression=literal(wanted.value))
    if isinstance(wanted, Above):
        return exp.GT(this=column, expression=literal(wanted.value))
    if isinstance(wanted, Below):
        return exp.LT(this=column, expression=literal(wanted.value))
    if isinstance(wanted, OneOf):
        return column.isin(*(literal(value) for value in wanted.values))
    if isinstance(wanted, (str, int, float)):
        return column.eq(literal(wanted))
    raise TypeError(f"not a value a column can be compared with: {wanted!r}")


def json_text(document: exp.Expr, key: str) -> exp.Expr:
    """*document* ->> '*key*': one key of a JSON column, as text. Built as the
    parser builds it, so it renders as "->>" (and matches the indexes on it)."""
    path = exp.JSONPath(expressions=[exp.JSONPathRoot(), exp.JSONPathKey(this=key)])
    return exp.JSONExtractScalar(this=document, expression=path, only_json_types=True)
