"""SqlWriter: the SQL text of the filter lines the SQL model copies (augment.py).

One writer per question. It knows the dataset alias and which optional
bids_datasets columns the database fills, and writes the grammar: literals,
comparisons, AND / OR / NOT, the EXISTS over a source table, text_match().
What a condition means (which codes, which words, which fallback) stays with
the caller.

The model and the readers of the generated SQL see this text, so its output
must not change by a character: any_of() of one part is that part, of
several a parenthesised OR; NOT is written as given.
"""

from __future__ import annotations

from typing import Collection, Iterable, Optional, Sequence

import sql_text
from sql_text import contains_pattern, sql_string
from text_terms import MODE_ALL, format_task_text_match, format_text_match

from . import catalogue as _catalogue
from .plan import RAGField

Condition = Optional[str]


class SqlWriter:
    def __init__(self, columns: Collection[str] = (), dataset: str = "d") -> None:
        self.columns = frozenset(columns)
        self.dataset = dataset

    # ── Columns ──────────────────────────────────────────────────────────────

    def has(self, column: str) -> bool:
        """True when the database fills the optional bids_datasets *column*."""
        return column in self.columns

    def column(self, name: str) -> str:
        """*name* as a column of the dataset row: "d.size_bytes"."""
        return f"{self.dataset}.{name}"

    # ── Values ───────────────────────────────────────────────────────────────

    @staticmethod
    def literal(value: str) -> str:
        return sql_string(value)

    def text_array(self, values: Iterable[str]) -> str:
        return "ARRAY[" + ", ".join(self.literal(v) for v in values) + "]::text[]"

    # ── Comparisons ──────────────────────────────────────────────────────────

    @staticmethod
    def is_one_of(column: str, values: Sequence[str]) -> str:
        """column = 'a' for one value, column IN ('a', 'b') for several (sql_text.is_one_of)."""
        return sql_text.is_one_of(column, values)

    @staticmethod
    def in_list(column: str, values: Iterable[str]) -> str:
        """column IN (...), also for one value (sql_text.in_list)."""
        return sql_text.in_list(column, values)

    def equals_any(self, column: str, values: Iterable[str]) -> str:
        """column = ANY(ARRAY[...]::text[])."""
        return f"{column} = ANY({self.text_array(values)})"

    def overlaps(self, column: str, values: Iterable[str]) -> str:
        """The array *column* shares a value with *values* (served by a GIN index)."""
        return f"{column} && {self.text_array(values)}"

    @staticmethod
    def compare(column: str, operator: str, number: float) -> str:
        """column <= 40; a whole number without decimals (40, not 40.0), others as given (0.5)."""
        if operator not in ("<", "<=", "=", ">=", ">"):
            raise ValueError(f"not a comparison: {operator!r}")
        written = str(int(number)) if float(number).is_integer() else str(number)
        return f"{column} {operator} {written}"

    def not_equal(self, column: str, value: str) -> str:
        return f"{column} <> {self.literal(value)}"

    @staticmethod
    def is_null(column: str) -> str:
        return f"{column} IS NULL"

    @staticmethod
    def is_not_null(column: str) -> str:
        return f"{column} IS NOT NULL"

    def matches(self, expression: str, pattern: str) -> str:
        """Case-insensitive regular expression match."""
        return f"{expression} ~* {self.literal(pattern)}"

    def not_matches(self, expression: str, pattern: str) -> str:
        return f"{expression} !~* {self.literal(pattern)}"

    @staticmethod
    def or_empty(column: str) -> str:
        """The column with NULL read as ''."""
        return f"COALESCE({column}, '')"

    def contains(self, column: str, value: Optional[str]) -> Condition:
        """column ILIKE '%value%'; None for no value."""
        pattern = contains_pattern(value)
        return f"{column} ILIKE {pattern}" if pattern else None

    # ── AND, OR, NOT ─────────────────────────────────────────────────────────
    # Parts that are None or empty are left out; nothing left gives None.

    @staticmethod
    def any_of(parts: Iterable[Condition]) -> Condition:
        kept = [p for p in parts if p]
        if len(kept) <= 1:
            return kept[0] if kept else None
        return "(" + " OR ".join(kept) + ")"

    @classmethod
    def widen(cls, condition: str, *more: Condition) -> str:
        """*condition*, or any of *more* that are given: a coded filter with its text fallback."""
        return cls.any_of([condition, *more]) or condition

    @staticmethod
    def conjunction(parts: Iterable[Condition]) -> Condition:
        """a AND b without parentheses: a WHERE clause, or a line of its own."""
        kept = [p for p in parts if p]
        return " AND ".join(kept) if kept else None

    @staticmethod
    def disjunction(parts: Iterable[Condition]) -> Condition:
        """a OR b without parentheses, for inside group()."""
        kept = [p for p in parts if p]
        return " OR ".join(kept) if kept else None

    @staticmethod
    def group(condition: str) -> str:
        """*condition* in parentheses, also when it is one term."""
        return f"({condition})"

    @staticmethod
    def all_of(parts: Iterable[Condition]) -> Condition:
        kept = [p for p in parts if p]
        if len(kept) <= 1:
            return kept[0] if kept else None
        return "(" + " AND ".join(kept) + ")"

    @staticmethod
    def negate(condition: Condition) -> Condition:
        """NOT *condition*, which must be one term: a call, an EXISTS or parenthesised."""
        return f"NOT {condition}" if condition else None

    @staticmethod
    def not_all_of(parts: Iterable[Condition]) -> Condition:
        """NOT (a AND b ...), parenthesised also for one part."""
        kept = [p for p in parts if p]
        return "NOT (" + " AND ".join(kept) + ")" if kept else None

    @staticmethod
    def not_true(condition: Condition) -> Condition:
        """NOT *condition*, where NULL counts as not true: a row that records nothing passes."""
        return f"NOT COALESCE({condition}, false)" if condition else None

    # ── Rows of other tables ─────────────────────────────────────────────────

    def exists(self, fields: Collection[RAGField], where: Condition) -> str:
        """EXISTS over the rows that store *fields* (RAGField.stored), for the dataset.

        All the fields must live in the same table: one EXISTS is one row.
        Columns of the dataset row itself (authors, funding) need no EXISTS.
        """
        if not where:
            raise ValueError("EXISTS without a condition")
        tables = {(f.stored.table, f.stored.alias) for f in fields}
        if len(tables) != 1:
            raise ValueError(f"{sorted(f.value for f in fields)} are not stored in one table")
        if not all(f.stored.needs_exists for f in fields):
            raise ValueError(f"{sorted(f.value for f in fields)} are columns of the dataset row: no EXISTS")
        (table, row), = tables
        return _catalogue.sources().rows.exists(table, row, self.dataset, where)

    def any_file(self, where: str, row: str) -> str:
        """EXISTS over the dataset's files (bids_objects as *row*) for which *where* holds."""
        return _catalogue.sources().file_metadata.any_file_text(self.dataset, where, row)

    def any_participant(self, where: Condition, row: str) -> str:
        """EXISTS over the dataset's participants (bids_participants as *row*) for which *where* holds."""
        if not where:
            raise ValueError("EXISTS without a condition")
        return _catalogue.sources().participants.any_row_text(self.dataset, where, row)

    def at_place(self, where: Condition) -> str:
        """EXISTS over the dataset's sites; *where* reads the place row as sp."""
        if not where:
            raise ValueError("EXISTS without a condition")
        return _catalogue.sources().sites.at_place_text(self.dataset, where)

    # ── Text search ──────────────────────────────────────────────────────────

    @staticmethod
    def text(alternatives: Iterable[str], mode: str = MODE_ALL) -> Condition:
        """text_match() for *alternatives* (text_terms.format_text_match)."""
        return format_text_match(alternatives, mode)

    @staticmethod
    def task_text(terms: Iterable[str]) -> Condition:
        """The text search behind a resolved task term (text_terms.format_task_text_match)."""
        return format_task_text_match(terms)
