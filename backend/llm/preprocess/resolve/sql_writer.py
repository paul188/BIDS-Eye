"""SqlWriter: the conditions of the filter lines the SQL model copies (augment.py).

One writer per question. It knows the dataset alias, which optional
bids_datasets columns the database fills, and where each field is stored
(the EXISTS over its table). The grammar itself (literals, comparisons,
AND / OR / NOT, text_match()) is services/sources/grammar.py, which the
vocabulary uses too. What a condition means (which codes, which words,
which fallback) stays with the caller.
"""

from __future__ import annotations

from typing import Collection, Iterable, Optional, Sequence

from vocabulary.conditions.sql_text import contains_pattern_text
from sqlglot import exp
from vocabulary.text_search.text_terms import MODE_ALL, task_text_condition, text_match_condition

from .. import service_layer_imports as _services
from ..plan import CatalogueField

Condition = Optional[exp.Expr]


def _grammar():
    """services/sources/grammar.py, through the one import point of preprocess."""
    return _services.sources().grammar


class SqlWriter:
    def __init__(self, columns: Collection[str] = (), dataset: str = "d") -> None:
        self.columns = frozenset(columns)
        self.dataset = dataset

    # ── Columns ──────────────────────────────────────────────────────────────

    def has(self, column: str) -> bool:
        """True when the database fills the optional bids_datasets *column*."""
        return column in self.columns

    def column(self, name: str) -> exp.Column:
        """*name* as a column of the dataset row: d.size_bytes."""
        return exp.column(name, table=self.dataset)

    @staticmethod
    def stored(field: CatalogueField) -> exp.Column:
        """The column that stores *field*: o2.task, p2.diagnosis, d.institutions."""
        return exp.column(field.stored.column, table=field.stored.alias)

    @staticmethod
    def place(name: str) -> exp.Column:
        """*name* as a column of the place row of at_place(): sp.city."""
        return exp.column(name, table=_services.sources().sites.PLACE_ROW)

    # ── Values and comparisons (services/sources/grammar.py) ─────────────────

    @staticmethod
    def literal(value: str) -> exp.Literal:
        return exp.Literal.string(value)

    @staticmethod
    def text_array(values: Iterable[str]) -> exp.Cast:
        return _grammar().text_array(values)

    @staticmethod
    def is_one_of(column: exp.Expr, values: Sequence[str]) -> exp.Expr:
        return _grammar().is_one_of(column, values)

    @staticmethod
    def in_list(column: exp.Expr, values: Iterable[str]) -> exp.In:
        return _grammar().in_list(column, values)

    @staticmethod
    def equals_any(column: exp.Expr, values: Iterable[str]) -> exp.EQ:
        return _grammar().equals_any(column, values)

    @staticmethod
    def overlaps(column: exp.Expr, values: Iterable[str]) -> exp.ArrayOverlaps:
        return _grammar().overlaps(column, values)

    @staticmethod
    def compare(column: exp.Expr, operator: str, number: int) -> exp.Expr:
        return _grammar().compare(column, operator, int(number))

    @staticmethod
    def matches(expression: exp.Expr, pattern: str) -> exp.RegexpILike:
        return _grammar().matches(expression, pattern)

    @staticmethod
    def not_matches(expression: exp.Expr, pattern: str) -> exp.Not:
        return _grammar().not_matches(expression, pattern)

    @staticmethod
    def or_empty(column: exp.Expr) -> exp.Coalesce:
        """The column with NULL read as ''."""
        return _grammar().or_value(column, "")

    @staticmethod
    def contains(column: exp.Expr, value: Optional[str]) -> Condition:
        """column ILIKE '%value%'; None for no value."""
        return _grammar().contains(column, contains_pattern_text(value))

    # ── AND, OR, NOT ─────────────────────────────────────────────────────────

    @staticmethod
    def any_of(parts: Iterable[Condition]) -> Condition:
        return _grammar().any_of(parts)

    @classmethod
    def widen(cls, condition: exp.Expr, *more: Condition) -> exp.Expr:
        """*condition*, or any of *more* that are given: a coded filter with its text fallback."""
        widened = cls.any_of([condition, *more])
        if widened is None:
            raise ValueError("widen() without a condition")
        return widened

    @staticmethod
    def all_of(parts: Iterable[Condition]) -> Condition:
        return _grammar().all_of(parts)

    @staticmethod
    def negate(condition: Condition) -> Condition:
        return _grammar().negate(condition)

    @staticmethod
    def not_all_of(parts: Iterable[Condition]) -> Condition:
        return _grammar().not_all_of(parts)

    @staticmethod
    def not_true(condition: Condition) -> Condition:
        return _grammar().not_true(condition)

    # ── Rows of other tables ─────────────────────────────────────────────────

    def exists(self, fields: Collection[CatalogueField], where: Condition) -> exp.Exists:
        """EXISTS over the rows that store *fields* (CatalogueField.stored), for the dataset.

        All the fields must live in the same table: one EXISTS is one row.
        Columns of the dataset row itself (authors, funding) need no EXISTS.
        """
        if where is None:
            raise ValueError("EXISTS without a condition")
        tables = {(f.stored.table, f.stored.alias) for f in fields}
        if len(tables) != 1:
            raise ValueError(f"{sorted(f.value for f in fields)} are not stored in one table")
        if not all(f.stored.needs_exists for f in fields):
            raise ValueError(f"{sorted(f.value for f in fields)} are columns of the dataset row: no EXISTS")
        (table, row), = tables
        return _services.sources().rows.has_row(table, where, row=row, alias=self.dataset)

    def any_file(self, where: exp.Expr, row: str) -> exp.Exists:
        """EXISTS over the dataset's files (bids_objects as *row*) for which *where* holds."""
        return _services.sources().file_metadata.any_file(where, row=row, alias=self.dataset)

    def at_place(self, where: Condition) -> exp.Exists:
        """EXISTS over the dataset's sites; *where* reads the place row as sp (place())."""
        if where is None:
            raise ValueError("EXISTS without a condition")
        return _services.sources().sites.at_place(where, alias=self.dataset)

    # ── Text search ──────────────────────────────────────────────────────────

    @staticmethod
    def text(alternatives: Iterable[str], mode: str = MODE_ALL) -> Condition:
        """text_match() for *alternatives* (text_terms.text_match_condition)."""
        return text_match_condition(alternatives, mode)

    @staticmethod
    def task_text(terms: Iterable[str]) -> Condition:
        """The text search behind a resolved task term (text_terms.task_text_condition)."""
        return task_text_condition(terms)
