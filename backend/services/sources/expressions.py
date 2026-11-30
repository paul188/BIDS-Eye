"""
services/sources/expressions.py
-------------------------------
Small sqlglot pieces the modules here share: a value as a literal, one key
of a JSON column as text.
"""

from __future__ import annotations

from typing import Union

from sqlglot import exp


def literal(value: Union[str, int, float]) -> exp.Expr:
    """A value as a SQL literal: a string quoted, a whole number without ".0"."""
    if isinstance(value, str):
        return exp.Literal.string(value)
    return exp.Literal.number(int(value) if float(value).is_integer() else value)


def json_text(document: exp.Expr, key: str) -> exp.Expr:
    """*document* ->> '*key*': one key of a JSON column, as text. Built as the
    parser builds it, so it renders as "->>" (and matches the indexes on it)."""
    path = exp.JSONPath(expressions=[exp.JSONPathRoot(), exp.JSONPathKey(this=key)])
    return exp.JSONExtractScalar(this=document, expression=path, only_json_types=True)
