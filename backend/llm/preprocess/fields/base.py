"""What the search fields have in common: SearchField.

A search field is a kind of name a question can ask for that a dataset may
store or only write in its text. Each term of it becomes one filter line of
its own:
    institution "Stanford": (d.institutions && ARRAY[...] OR text_match(...))
    not institution "MIT": NOT COALESCE(d.institutions && ARRAY[...], false)
The fields differ only in where the stored values are and how a condition
reads them; reading the plan, the resolved names and the line format are
here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Collection, Dict, Iterable, List, Optional

from ..plan import QueryPlan, RAGField, ResolvedTerms


def present(terms: Iterable[str]) -> List[str]:
    """*terms* without blank ones and repeats, in order."""
    return list(dict.fromkeys(t for t in terms if t and t.strip()))


class SearchField(ABC):
    """One field whose terms become filter lines of their own."""

    # Starts each line: 'institution "Stanford": ...', 'not institution ...'.
    label: ClassVar[str]
    # The retriever resolves the terms to stored values; None: the field
    # resolves them itself in condition().
    rag_field: ClassVar[Optional[RAGField]] = None

    @abstractmethod
    def asked(self, plan: QueryPlan) -> List[str]:
        """The plan's terms that datasets must match."""

    def excluded(self, plan: QueryPlan) -> List[str]:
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

    def has_terms(self, plan: QueryPlan) -> bool:
        return bool(present(self.asked(plan)) or present(self.excluded(plan)))

    def lines(self, plan: QueryPlan, resolved: List[ResolvedTerms],
              unresolved: List[str], available_columns: Collection[str]) -> List[str]:
        """The filter lines: excluded terms first, then the asked ones.

        A term the retriever resolved or missed counts as asked even when the
        plan's own list lacks it.
        """
        stored: Dict[str, List[str]] = {}
        for r in resolved:
            if self.rag_field is not None and r.field == self.rag_field:
                for term, values in r.term_to_codes.items():
                    stored.setdefault(term, []).extend(values)
        excluded = present(self.excluded(plan))
        asked = [t for t in present(self.asked(plan) + list(stored) + list(unresolved))
                 if t not in excluded]

        lines: List[str] = []
        for term in excluded:
            condition = self.excluded_condition(term, stored.get(term, []), available_columns)
            if condition:
                lines.append(f'  not {self.label} "{_label(term)}": {condition}')
        for term in asked:
            condition = self.condition(term, stored.get(term, []), available_columns)
            if condition:
                lines.append(f'  {self.label} "{_label(term)}": {condition}')
        return lines


def _label(term: str) -> str:
    return term.replace('"', "'")
