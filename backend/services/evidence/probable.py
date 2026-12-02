"""
services/evidence/probable.py
-----------------------------
Evidence that a condition probably holds for a dataset it does not hold for
as generated: its words match only in a paper, a weaker form of its text
search matches, or the dataset's own text names the asked value.

The kinds of one field are written with the field: the age group
(uncertain/fields/age/), participant sex (fields/sex/), scanner values
(fields/scanner/), the patient count (uncertain/classify.py).
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, List, Optional, Sequence, Tuple

from services.evidence.base import Source, Strength, UncertainEvidence
from sqlglot import exp

from services.sources import papers, query, search_index


@dataclass(frozen=True)
class TextSearch:
    """One text search of a condition."""
    query: str                   # tsquery on the stemmed vector
    guard: Optional[str] = None  # tsquery on the exact vector: the word forms asked for


def _any_of(conditions) -> str:
    """SQL: one of *conditions* holds; each written once."""
    unique = list({query.sql(condition): condition for condition in conditions}.values())
    return query.sql(exp.or_(*unique))


@dataclass(frozen=True)
class ProbablePaperOnlyEvidence(UncertainEvidence):
    """Probable: the text searches match only a paper the dataset names,
    not its own text: "found only in a paper the dataset names". *searches* are without weight labels: paper text carries the
    lowest weight, so a search scoped to the name could never reach it."""
    searches: Tuple[TextSearch, ...]
    alias: str = field(kw_only=True)   # the dataset row of the query
    source: Source = field(default=Source.PAPERS, kw_only=True)
    strength: Strength = field(default=Strength.PROBABLE, kw_only=True)

    def sql(self) -> Optional[str]:
        # Exact word forms count in the paper as in the dataset's text.
        return _any_of(papers.only_in_papers(search.query, search.guard, alias=self.alias)
                       for search in self.searches)

    def reason(self) -> str:
        return "found only in a paper the dataset names"

    def score(self) -> float:
        # 41.6% of 101 judged rows relevant, against 86.1% of confirmed rows
        # (recall benchmark, development questions, LLM judge, 2026-11-13).
        return 0.48


def _listed(terms: Sequence[str], limit: int) -> str:
    return ", ".join(terms[:limit]) + (" …" if len(terms) > limit else "")


def _words_missing(words: Sequence[str]) -> str:
    return f"matches only part of the search; missing: {_listed(words, 4)}"


def _readme_only(terms: Sequence[str]) -> str:
    """*terms*: the words whose search was widened to the whole README; may be empty."""
    if not terms:
        return "the search term appears only further down in the README"
    shown = " / ".join(f'"{t}"' for t in terms[:2]) + (" …" if len(terms) > 2 else "")
    return f"{shown} appears only further down in the README"


class Weakening(str, Enum):
    """How a text search was made weaker."""
    WORDS_MISSING = "words_missing"        # some of its words were dropped
    WORDS_APART = "words_apart"            # a 'near' search: its words anywhere
    EXCLUDED_MEANING = "excluded_meaning"  # a meaning the search excluded is let in
    README_ONLY = "readme_only"            # every word, but anywhere in the text


@dataclass(frozen=True)
class WeakenedSearch:
    """One text search in a weaker form (services/uncertain/text.py)."""
    search: TextSearch
    column: str                  # the stemmed vector it runs on
    guard_column: Optional[str]  # the exact vector of its guard
    weakening: Weakening
    # WORDS_MISSING: the dropped words. WORDS_APART: the words searched
    # apart. EXCLUDED_MEANING: the words of the excluded meanings.
    # README_ONLY: the words of the search.
    words: Tuple[str, ...]

    def condition(self, alias: str) -> exp.Condition:
        # The weaker form still needs the word forms that were asked for:
        # "ageing" relaxed to its stem would be every README with an age.
        if self.search.guard and self.guard_column:
            return search_index.match_in_forms(self.search.query, self.column, self.search.guard,
                                               self.guard_column, alias=alias)
        return search_index.match(self.search.query, self.column, alias=alias)


@dataclass(frozen=True)
class ProbableWeakerSearchEvidence(UncertainEvidence):
    """Probable: a text search matches only in a weaker form (Weakening):
    "matches only part of the search; missing: …"."""
    searches: Tuple[WeakenedSearch, ...]
    alias: str = field(kw_only=True)   # the dataset row of the query
    source: Source = field(default=Source.TEXT, kw_only=True)
    strength: Strength = field(default=Strength.PROBABLE, kw_only=True)

    def sql(self) -> Optional[str]:
        return _any_of(search.condition(self.alias) for search in self.searches)

    def score(self) -> float:
        # 31.7% of 555 judged rows relevant, against 86.1% of confirmed rows
        # (recall benchmark, LLM judge, 2026-11-13;
        # reports/Probabilistic ranking for Bids Eye search.md).
        return 0.37

    def _words(self, weakening: Weakening) -> List[str]:
        return list(dict.fromkeys(word for search in self.searches
                                  if search.weakening == weakening for word in search.words))

    def reason(self) -> str:
        # One text serves every dataset at this level, so the weaker forms of
        # a topic search are named as alternatives: either may be why a
        # dataset is here.
        loose = []
        if apart := self._words(Weakening.WORDS_APART):
            loose.append(f"the words {_listed(apart, 3)} occur, but not together")
        if excluded := self._words(Weakening.EXCLUDED_MEANING):
            loose.append("a related term occurs next to a meaning the search excludes "
                         f"({_listed(excluded, 3)})")
        parts = [", or ".join(loose)] if loose else []
        shortened = any(search.weakening in (Weakening.WORDS_MISSING, Weakening.README_ONLY)
                        for search in self.searches)
        if shortened or not parts:
            missing = self._words(Weakening.WORDS_MISSING)
            parts.append(_words_missing(missing) if missing
                         else _readme_only(self._words(Weakening.README_ONLY)))
        return "; ".join(parts)


@dataclass(frozen=True)
class ProbableWordsApartEvidence(ProbableWeakerSearchEvidence):
    """Probable: every word of a 'near' search occurs, but not close
    together: "the words structural, connectivity occur, but not together".

    Every word the user asked for is there, so a dataset met only this way
    does not use up an unconfirmed condition: "Structural and effective brain
    connectivity" (ds005448) was dropped for "structural connectivity" next to
    another condition it met only in part (gold request qf31, 2026-12-02)."""
    counts_as_unsure: ClassVar[bool] = False


@dataclass(frozen=True)
class ProbableCoreOfTermEvidence(UncertainEvidence):
    """Probable: the generated query shortened a term to its core ("physical
    exercise" searched as "exercise", services/fulltext/text_search.py), and
    the dataset has the core but not the *missing* words."""
    core: str   # the SQL of the core search, as generated
    missing: Tuple[str, ...] = ()
    source: Source = field(default=Source.TEXT, kw_only=True)
    strength: Strength = field(default=Strength.PROBABLE, kw_only=True)

    def sql(self) -> Optional[str]:
        return self.core

    def reason(self) -> str:
        return _words_missing(self.missing)


@dataclass(frozen=True)
class ProbableNamedInTextEvidence(UncertainEvidence):
    """Probable: the field is not recorded, but the dataset's name,
    description or README names the asked value: "22 women", "infants", "7T". Each field has its subclass,
    which holds the asked value and writes sql() and reason()."""
    alias: str = field(kw_only=True)   # the dataset row of the query
    source: Source = field(default=Source.TEXT, kw_only=True)
    strength: Strength = field(default=Strength.PROBABLE, kw_only=True)

    @abstractmethod
    def reason(self) -> str:
        """What the result card says: the text depends on the field."""
