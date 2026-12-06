"""What the search fields have in common: SearchField.

A search field is a kind of thing a question can ask for that a dataset may
store or only write in its text. Its terms become filter lines of their own:
    institution "Stanford": (d.institutions && ARRAY[...] OR text_match(...))
    not institution "MIT": NOT COALESCE(d.institutions && ARRAY[...], false)
The fields differ in where the stored values are and how a condition reads
them; reading the plan, the resolved values and the line format are here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Collection, Dict, Iterable, List, Optional
from services.schema.fields import CatalogueField

from .. import catalogue
from ..plan import PlanAnswer, ResolvedTerms


def present(terms: Iterable[str]) -> List[str]:
    """*terms* without blank ones and repeats, in order."""
    return list(dict.fromkeys(t for t in terms if t and t.strip()))


def term_key(term: str) -> str:
    """*term* compared without case and extra spaces."""
    return " ".join((term or "").lower().split())


def exists(fields: Collection[CatalogueField], where: str) -> str:
    """EXISTS over the rows that store *fields* (CatalogueField.stored), for dataset d.

    All the fields must live in the same table: one EXISTS is one row.
    Columns of the dataset row itself (authors, funding) need no EXISTS.
    """
    columns = {(f.stored.table, f.stored.alias) for f in fields}
    if len(columns) != 1:
        raise ValueError(f"{sorted(f.value for f in fields)} are not stored in one table")
    if not all(f.stored.needs_exists for f in fields):
        raise ValueError(f"{sorted(f.value for f in fields)} are columns of the dataset row: no EXISTS")
    (table, alias), = columns
    return catalogue.sources().rows.exists(table, alias, "d", where)


def quoted(term: str) -> str:
    """*term* for a line label: its double quotes made single."""
    return term.replace('"', "'")


class SearchField(ABC):
    """One field whose terms become filter lines of their own."""

    # Starts each line: 'institution "Stanford": ...', 'not institution ...'.
    label: ClassVar[str]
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
    def condition(self, term: str, stored: List[str],
                  available_columns: Collection[str]) -> Optional[str]:
        """SQL for datasets that match *term*; *stored* are its resolved values.

        None leaves the term out.
        """

    def excluded_condition(self, term: str, stored: List[str],
                           available_columns: Collection[str]) -> Optional[str]:
        """SQL for datasets that do not match *term*; None leaves it out."""
        return None

    def has_terms(self, plan: PlanAnswer) -> bool:
        return bool(present(self.asked(plan)) or present(self.excluded(plan)))

    def stored(self, resolved: List[ResolvedTerms]) -> Dict[str, List[str]]:
        """term → the values the retriever resolved it to."""
        stored: Dict[str, List[str]] = {}
        for r in resolved:
            if self.rag_field is not None and r.field == self.rag_field:
                for term, values in r.term_to_codes.items():
                    stored.setdefault(term, []).extend(values)
        return stored

    def asked_lines(self, plan: PlanAnswer, resolved: List[ResolvedTerms],
                    unresolved: List[str], available_columns: Collection[str]) -> List[str]:
        """One line per asked term. A term the retriever resolved or missed
        counts as asked even when the plan's own list lacks it."""
        stored = self.stored(resolved)
        excluded = present(self.excluded(plan))
        lines: List[str] = []
        for term in present(self.asked(plan) + list(stored) + list(unresolved)):
            if term in excluded:
                continue
            condition = self.condition(term, stored.get(term, []), available_columns)
            if condition:
                lines.append(f'  {self.label} "{quoted(term)}": {condition}')
        return lines

    def excluded_lines(self, plan: PlanAnswer, resolved: List[ResolvedTerms],
                       unresolved: List[str], available_columns: Collection[str]) -> List[str]:
        """One line per excluded term."""
        stored = self.stored(resolved)
        lines: List[str] = []
        for term in present(self.excluded(plan)):
            condition = self.excluded_condition(term, stored.get(term, []), available_columns)
            if condition:
                lines.append(f'  not {self.label} "{quoted(term)}": {condition}')
        return lines

    def lines(self, plan: PlanAnswer, resolved: List[ResolvedTerms],
              unresolved: List[str], available_columns: Collection[str]) -> List[str]:
        """The filter lines: excluded terms first, then the asked ones."""
        return (self.excluded_lines(plan, resolved, unresolved, available_columns)
                + self.asked_lines(plan, resolved, unresolved, available_columns))

    def unresolved_left(self, plan: PlanAnswer, unresolved: List[str]) -> List[str]:
        """The unresolved terms this field writes no line for: the
        VOCABULARY MISS block searches them."""
        return []
