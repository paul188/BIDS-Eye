"""What the search fields have in common: SearchField.

A search field is a kind of thing a question can ask for that a dataset may
store or only write in its text. Its terms become filter lines of their own:
    institution "Stanford": (d.institutions && ARRAY[...] OR text_match(...))
    not institution "MIT": NOT COALESCE(d.institutions && ARRAY[...], false)
The fields differ in where the stored values are and how a condition reads
them; reading the plan and the resolved values are here, the line format
in filters.py.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Dict, Iterable, List, Optional

from ...filters import FilterKind, FilterLine
from ...plan import PlanAnswer, CatalogueField, CodesByField
from ..sql_writer import Condition, SqlWriter


def present(terms: Iterable[str]) -> List[str]:
    """*terms* without blank ones and repeats, in order."""
    return list(dict.fromkeys(t for t in terms if t and t.strip()))


def term_key(term: str) -> str:
    """*term* compared without case and extra spaces."""
    return " ".join((term or "").lower().split())


class SearchField(ABC):
    """One field whose terms become filter lines of their own."""

    # The kind of its lines: 'institution "Stanford": ...', 'not institution ...'.
    kind: ClassVar[FilterKind]
    excluded_kind: ClassVar[Optional[FilterKind]] = None
    # The retriever resolves the terms to stored values; None: the field
    # resolves them itself in condition().
    rag_field: ClassVar[Optional[CatalogueField]] = None

    @abstractmethod
    def asked(self, plan: PlanAnswer) -> List[str]:
        """The plan's terms that datasets must match."""

    def excluded(self, plan: PlanAnswer) -> List[str]:
        """The plan's terms that datasets must not match."""
        return []

    @abstractmethod
    def condition(self, term: str, stored: List[str], sql: SqlWriter) -> Condition:
        """The condition for datasets that match *term*; *stored* are its resolved values.

        None leaves the term out.
        """

    def excluded_condition(self, term: str, stored: List[str], sql: SqlWriter) -> Condition:
        """The condition for datasets that do not match *term*; None leaves it out."""
        return None

    def has_terms(self, plan: PlanAnswer) -> bool:
        return bool(present(self.asked(plan)) or present(self.excluded(plan)))

    def stored(self, resolved: CodesByField) -> Dict[str, List[str]]:
        """term → the values the retriever resolved it to."""
        if self.rag_field is None:
            return {}
        return {term: list(values) for term, values in resolved.get(self.rag_field, {}).items()}

    def asked_lines(self, plan: PlanAnswer, resolved: CodesByField,
                    unresolved: List[str], sql: SqlWriter) -> List[FilterLine]:
        """One line per asked term. A term the retriever resolved or missed
        counts as asked even when the plan's own list lacks it."""
        stored = self.stored(resolved)
        excluded = present(self.excluded(plan))
        lines: List[FilterLine] = []
        for term in present(self.asked(plan) + list(stored) + list(unresolved)):
            if term in excluded:
                continue
            condition = self.condition(term, stored.get(term, []), sql)
            if condition:
                lines.append(FilterLine(kind=self.kind, terms=[term], condition=condition))
        return lines

    def excluded_lines(self, plan: PlanAnswer, resolved: CodesByField,
                       unresolved: List[str], sql: SqlWriter) -> List[FilterLine]:
        """One line per excluded term."""
        stored = self.stored(resolved)
        lines: List[FilterLine] = []
        for term in present(self.excluded(plan)):
            condition = self.excluded_condition(term, stored.get(term, []), sql)
            if condition and self.excluded_kind is not None:
                lines.append(FilterLine(kind=self.excluded_kind, terms=[term], condition=condition))
        return lines

    def lines(self, plan: PlanAnswer, resolved: CodesByField,
              unresolved: List[str], sql: SqlWriter) -> List[FilterLine]:
        """The filter lines: excluded terms first, then the asked ones."""
        return (self.excluded_lines(plan, resolved, unresolved, sql)
                + self.asked_lines(plan, resolved, unresolved, sql))

    def unresolved_left(self, plan: PlanAnswer, unresolved: List[str]) -> List[str]:
        """The unresolved terms this field writes no line for: the
        VOCABULARY MISS block searches them."""
        return []
