"""Filters the tests hand to the plan compiler and the SQL rewriter, as augment.py writes them."""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

from sqlglot import exp

from preprocess import DbMissNote, FilterKind, FilterLine, Filters, MissedTerm, VocabularyMissNote
from services.sources.query import written


def sql_of(condition: Optional[exp.Expr]) -> Optional[str]:
    """A condition the vocabulary built, as the SQL model reads it; None stays None."""
    return None if condition is None else written(condition)


def line(kind: FilterKind, condition: Union[str, exp.Expr] = "", *terms: str, **fields: Any) -> FilterLine:
    """One filter line: line(FilterKind.SCAN, "EXISTS (SELECT 1 ...)", "EEG")."""
    return FilterLine(kind=kind, condition=condition, terms=list(terms), **fields)


def lines(*entries: Any) -> Filters:
    return Filters(entries=list(entries))


def missed(*terms: Tuple[str, str, Optional[str]]) -> VocabularyMissNote:
    """A vocabulary-miss note from (field, term, search) triples."""
    return VocabularyMissNote(missed=[MissedTerm(field=f, term=t, search=s) for f, t, s in terms])


def db_miss(**codes: list) -> DbMissNote:
    return DbMissNote(codes=codes)
