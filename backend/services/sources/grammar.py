"""
services/sources/grammar.py
---------------------------
The grammar of a condition as sqlglot trees: values, comparisons, AND / OR /
NOT, and the text_match() placeholder. The vocabulary (criteria.py,
bids_entities.py) and the filter lines (llm/preprocess/resolve/sql_writer.py) build
their conditions with it, so a condition has one shape wherever it is built.

The SQL model reads these trees rendered (query.written), so their shape is
the text it has always read: any_of() of one part is that part, of several a
parenthesised OR; all_of() of several a parenthesised AND; NOT is written as
given.

Parts that are None are left out; nothing left gives None. AND / OR copy
their parts: one condition may stand in two places.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Union, overload

from sqlglot import exp

from services.sources.expressions import literal

Condition = Optional[exp.Expr]
Number = Union[int, float]

_COMPARISONS = {"<": exp.LT, "<=": exp.LTE, "=": exp.EQ, ">=": exp.GTE, ">": exp.GT, "<>": exp.NEQ}


# ── Values ───────────────────────────────────────────────────────────────────

def text_array(values: Iterable[str]) -> exp.Cast:
    """ARRAY['a', 'b'] as text[]."""
    return exp.cast(exp.Array(expressions=[exp.Literal.string(v) for v in values]),
                    exp.DataType.build("text[]", dialect="postgres"))


# ── Comparisons ──────────────────────────────────────────────────────────────

def compare(column: exp.Expr, operator: str, value: Union[Number, str, exp.Expr]) -> exp.Expr:
    """*column* <operator> *value*; a number is written without ".0"."""
    if operator not in _COMPARISONS:
        raise ValueError(f"not a comparison: {operator!r}")
    right = value if isinstance(value, exp.Expr) else literal(value)
    return _COMPARISONS[operator](this=column.copy(), expression=right)


def is_one_of(column: exp.Expr, values: Sequence[str]) -> exp.Expr:
    """column = 'a' for one value, column IN ('a', 'b') for several."""
    if len(values) == 1:
        return exp.EQ(this=column.copy(), expression=exp.Literal.string(values[0]))
    return in_list(column, values)


def in_list(column: exp.Expr, values: Iterable[str]) -> exp.In:
    """column IN (...), also for one value."""
    return exp.In(this=column.copy(), expressions=[exp.Literal.string(v) for v in values])


def equals_any(column: exp.Expr, values: Iterable[str]) -> exp.EQ:
    """column = ANY(ARRAY[...]::text[])."""
    return exp.EQ(this=column.copy(), expression=exp.Any(this=exp.paren(text_array(values), copy=False)))


def overlaps(column: exp.Expr, values: Iterable[str]) -> exp.ArrayOverlaps:
    """The array *column* shares a value with *values* (served by a GIN index)."""
    return exp.ArrayOverlaps(this=column.copy(), expression=text_array(values))


def matches(expression: exp.Expr, pattern: str) -> exp.RegexpILike:
    """Case-insensitive regular expression match: expression ~* 'pattern'."""
    return exp.RegexpILike(this=expression.copy(), expression=exp.Literal.string(pattern))


def not_matches(expression: exp.Expr, pattern: str) -> exp.Not:
    """expression !~* 'pattern'."""
    return exp.Not(this=matches(expression, pattern))


def is_null(expression: exp.Expr) -> exp.Is:
    return exp.Is(this=expression.copy(), expression=exp.Null())


def is_not_null(expression: exp.Expr) -> exp.Not:
    """expression IS NOT NULL."""
    return exp.Not(this=is_null(expression))


def or_value(expression: exp.Expr, default: Union[Number, str]) -> exp.Coalesce:
    """*expression* with NULL read as *default*: COALESCE(expression, default)."""
    return exp.Coalesce(this=expression.copy(), expressions=[literal(default)])


def contains(column: exp.Expr, pattern: Optional[str]) -> Condition:
    """column ILIKE 'pattern' (a pattern from sql_text.contains_pattern_text); None for none."""
    return exp.ILike(this=column.copy(), expression=exp.Literal.string(pattern)) if pattern else None


# ── AND, OR, NOT ─────────────────────────────────────────────────────────────

def _kept(parts: Iterable[Condition]) -> List[exp.Expr]:
    return [p for p in parts if p is not None]


def any_of(parts: Iterable[Condition]) -> Condition:
    """(a OR b ...); one part as it is."""
    kept = _kept(parts)
    if len(kept) <= 1:
        return kept[0] if kept else None
    return exp.paren(exp.or_(*kept), copy=False)


def all_of(parts: Iterable[Condition]) -> Condition:
    """(a AND b ...); one part as it is."""
    kept = _kept(parts)
    if len(kept) <= 1:
        return kept[0] if kept else None
    return exp.paren(exp.and_(*kept), copy=False)


@overload
def negate(condition: exp.Expr) -> exp.Expr: ...
@overload
def negate(condition: None) -> None: ...
def negate(condition: Condition) -> Condition:
    """NOT *condition*, which must be one term: a call, an EXISTS or parenthesised."""
    return exp.Not(this=condition.copy()) if condition is not None else None


def not_all_of(parts: Iterable[Condition]) -> Condition:
    """NOT (a AND b ...), parenthesised also for one part."""
    kept = _kept(parts)
    return exp.Not(this=exp.paren(exp.and_(*kept), copy=False)) if kept else None


@overload
def not_true(condition: exp.Expr) -> exp.Expr: ...
@overload
def not_true(condition: None) -> None: ...
def not_true(condition: Condition) -> Condition:
    """NOT *condition*, where NULL counts as not true: a row that records nothing passes."""
    if condition is None:
        return None
    return exp.Not(this=exp.Coalesce(this=condition.copy(), expressions=[exp.false()]))


# ── Text search ──────────────────────────────────────────────────────────────

def text_match(arguments: Optional[Sequence[str]]) -> Condition:
    """The text_match() placeholder with *arguments* (text_terms.text_match_arguments);
    the backend expands it into full-text predicates."""
    if not arguments:
        return None
    return exp.Anonymous(this="text_match", expressions=[exp.Literal.string(a) for a in arguments])
