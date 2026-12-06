"""
services/uncertain/classify.py
----------------------------------
Which evidence a top-level AND condition can have (classify): text, ages,
diagnosis, sex, scanner fields, matches only in a paper the dataset names
(paper_atoms), and "at least N participants with a diagnosis"
(patient_count).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

try:  # sqlglot is a backend dependency; keep the module importable without it
    from sqlglot import exp
except ImportError:  # pragma: no cover
    exp = None  # type: ignore[assignment]

import cohort_count
from services import sql_tree
from services.fulltext.text_search import Clause
from services.fulltext.tsquery import is_near, query_words, without_labels
from services.uncertain.conditions import ClauseEvidence
from services.uncertain.text import relax_text_condition
from services.evidence.base import Source
from services.evidence.branches import confirming_evidence
from services.evidence.confirmed import ConfirmedEvidence
from services.evidence.possible import PossibleNotRecordedEvidence
from services.evidence.probable import (ProbableCoreOfTermEvidence, ProbableEvidence, ProbablePaperOnlyEvidence,
                                        TextSearch)
from services.schema.tables import SEARCH_VECTORS
from services.sources import dataset_columns, dataset_text, query
from services.uncertain import fields
from services.uncertain.fields.age.patterns import age_group_words, other_age_group_words
from services.uncertain.fields.scanner.evidence import sidecar
from services.schema.value_types import AGE


# ── Which conditions may be uncertain ───────────────────────────────────────
# This block and soft_kind() are the one place that decides it. classify()
# below only builds the weaker forms for what soft_kind() let through.
#
# A condition may be uncertain when a dataset can fail it without
# contradicting it: it reads a field a dataset may not record, or it is a
# text search and the dataset uses other words. Which table holds the field
# plays no part in that.

# Fields a dataset may not record: one file each in fields/, listed in
# fields.FIELDS. A column of one of them makes a condition of that field's
# kind (fields.KIND_OF_COLUMN).

# Sidecar values (field strength, echo times …) are recorded with the files.
# Field strength and scanner make or model can be missing there and named in
# the README instead: scanner.evidence.sidecar makes those three uncertain and leaves
# the other keys hard.
SIDECAR_COLUMN = "other_entities"

# Fields that stay hard although a README could name the value.
#   institutions  A resolved institution filter is evidence from the scanner
#                 headers. Its weaker form would be the name anywhere in the
#                 README or a paper, and those mentions are mostly suppliers,
#                 software and citations ('kindly provided by … Harvard
#                 Medical School', surfer.nmr.mgh.harvard.edu).
#   species       The README of a human study says 'mouse click', and the
#                 title/description fallback for unlabelled datasets is
#                 already part of the condition.
HARD_FIELDS = {"institutions", "species"}

# Every field neither in fields/ nor here is hard: modality, file types, size, subject
# counts and the like come from the files themselves, so a dataset that
# fails them is contradicted.


def _joined_row_tables(node, alias: str) -> set:
    """The joined tables whose rows *node* reads directly, not in a subquery.

    "p.age < 12" on a joined participant row is true or false per row; the
    tier needs one answer per dataset. Inside EXISTS(…) there is one.
    """
    tables = {column.table or "" for column in node.find_all(exp.Column)
              if column.find_ancestor(exp.Subquery, exp.Exists) is None}
    return tables - {alias, ""}


def _denies_a_sidecar_value(node) -> bool:
    """A NOT stands around a sidecar value; "IS NOT NULL" only asks that it is recorded."""
    def asks_if_recorded(negation) -> bool:
        inner = negation.this.unnest() if isinstance(negation, exp.Not) else None
        return isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null)

    return any(sql_tree.is_negation(a) and not asks_if_recorded(a)
               for column in node.find_all(exp.Column) if column.name.lower() == SIDECAR_COLUMN
               for a in sql_tree.ancestors(column, node))


def soft_kind(clause: Clause, alias: str) -> Optional[str]:
    """The kind of uncertain condition *clause* may become; None: a hard filter.

    The rules, in this order:
      1. Negated: hard.
      2. Reads a sidecar value: "sidecar"; hard when it denies one
         ("not GE"): a text naming the value is no evidence for it.
      3. Reads a HARD_FIELDS column: hard.
      4. Reads a joined table's row outside a subquery: hard.
      5. "At least N participants who are X" (cohort_count.py): "patient_count".
      6. Reads columns of one field in fields/: that field's kind ("age",
         "diagnosis", "sex"). Of two fields in one condition: hard.
      7. Holds a text search: "text".
      8. Anything else: hard.

    A kind is permission, not a promise: classify() still returns None when
    the condition has no weaker form (a one-word text search, a sidecar key
    other than field strength, make or model).
    """
    node = clause.node
    if isinstance(node, exp.Not):
        return None
    columns = {column.name.lower() for column in node.find_all(exp.Column)}
    if SIDECAR_COLUMN in columns:
        return None if _denies_a_sidecar_value(node) else "sidecar"
    if columns & HARD_FIELDS:
        return None
    if _joined_row_tables(node, alias):
        return None
    if cohort_count.find(node) is not None:
        return "patient_count"
    kinds = {fields.KIND_OF_COLUMN[column] for column in columns & fields.KIND_OF_COLUMN.keys()}
    if len(kinds) > 1:
        return None
    if kinds:
        return kinds.pop()
    if clause.find(stemmed=True):
        return "text"
    return None


def paper_searches(clause: Clause) -> Tuple[TextSearch, ...]:
    """The positive text searches of the condition *clause*, as they are run on paper text.

    Without labels: paper text carries the lowest weight, so a search scoped
    to the name and short fields could never reach it.
    """
    return tuple(TextSearch(without_labels(search.query),
                            without_labels(search.guard.query) if search.guard else None)
                 for search in clause.find(stemmed=True, negated=False))


def _positive_words(clause: Clause) -> set:
    return {word for search in clause.find(stemmed=True, negated=False)
            for word in query_words(search.query)}


def loose_term(clause: Clause, alias: str, papers: bool = False) -> Optional[ClauseEvidence]:
    """The ClauseEvidence of a loose term that lost words, else None.

    services/fulltext/text_search.py writes such a term as (every word OR
    core): "physical exercise", found in 1 dataset, searches "exercise". The
    datasets with every word are confirmed; those with the core alone are
    probable ("missing: physical"). Recognised as an OR of two text searches
    whose right side uses only some of the left side's words.
    """
    node = clause.node
    if not isinstance(node, exp.Or):
        return None
    if any(column.name.lower() not in SEARCH_VECTORS for column in node.find_all(exp.Column)):
        return None
    every_word = node.left.sql(dialect="postgres")
    core = node.right.sql(dialect="postgres")
    # A topic search (phrase OR alternatives AND NOT unwanted meanings, or a
    # 'near' search) has its own weaker forms (text.relax_text_condition).
    if node.find(exp.Not) is not None or is_near(every_word):
        return None
    left, right = clause.part(node.left), clause.part(node.right)
    words, core_words = _positive_words(left), _positive_words(right)
    if not core_words or not core_words < words:
        return None
    return ClauseEvidence(kind="text", sql=every_word,
                          confirming=confirming_evidence(left, alias), evidence=(
        # The core only in a paper: the rows the core's own paper form had before.
        *_paper_only(right, alias, papers),
        ProbableCoreOfTermEvidence(core, missing=tuple(sorted(words - core_words))),
    ))


def _paper_only(clause: Clause, alias: str, papers: bool) -> Tuple[ProbableEvidence, ...]:
    """The evidence that the text searches of the condition *clause* match only
    in a paper; none without paper text or without a positive text search."""
    searches = paper_searches(clause) if papers else ()
    return (ProbablePaperOnlyEvidence(searches, alias=alias),) if searches else ()


def classify(clause: Clause, alias: str, papers: bool = False) -> Optional[ClauseEvidence]:
    """A ClauseEvidence for a condition that may be uncertain, else None.

    *papers*: the database has paper text and it may serve as evidence.
    """
    if isinstance(clause.node, exp.Paren):
        clause = clause.part(clause.node.this)
    node = clause.node
    # Whether the condition may be uncertain is decided in soft_kind() alone;
    # from here on only its weaker forms are built.
    kind = soft_kind(clause, alias)
    if kind is None:
        return None
    sql = node.sql(dialect="postgres")
    if kind == "sidecar":
        return sidecar(clause, alias)
    confirming = confirming_evidence(clause, alias)
    if kind == "patient_count":
        return _patient_count(node, alias, confirming)
    if kind == "text":
        loose = loose_term(clause, alias, papers)
        if loose is not None:
            return loose
    # Part of a text search the condition holds, anywhere in the text.
    relaxed = relax_text_condition(clause, alias)
    weaker_search: Tuple[ProbableEvidence, ...] = (relaxed,) if relaxed else ()
    paper = _paper_only(clause, alias, papers)
    if kind != "text":
        # A field a dataset may not record. What is particular to the field
        # is in its file (fields/); the steps are the same for all.
        field = fields.BY_KIND[kind]
        # The dataset's own text names the asked value: counts in place of a
        # part of the search.
        named = field.named_in_text(node, alias) if field.named_in_text else None
        weaker: Tuple[ProbableEvidence, ...] = (named,) if named is not None else weaker_search
        if field.paper_evidence:
            # Without it a paper-only match is 'possible' like any other
            # dataset that records nothing.
            weaker = paper + weaker
        records = field.recorded(alias)
        not_recorded = PossibleNotRecordedEvidence(field.label, field.unrecorded_score)
        evidence = ((*weaker, *records, not_recorded) if field.text_beats_recorded
                    else (*records, *weaker, not_recorded))
        return ClauseEvidence(kind=kind, sql=sql, evidence=evidence, confirming=confirming)
    if relaxed or paper:
        return ClauseEvidence(kind="text", sql=sql, evidence=(*paper, *weaker_search),
                              confirming=confirming)
    return None


@dataclass(frozen=True)
class ProbableParticipantsNotCountedEvidence(ProbableEvidence):
    """Probable, for "at least N participants who are X" (*cohort*): the
    participant rows that meet the criteria, those that do not record one,
    and the subjects without a row could still make N."""
    cohort: cohort_count.Cohort
    alias: str = dataclasses.field(kw_only=True)   # the dataset row of the query
    source: Source = dataclasses.field(default=Source.NOT_RECORDED, kw_only=True)

    def sql(self) -> Optional[str]:
        from services.schema.tables import datasets
        stored = dataset_columns.value(datasets.c.n_subjects.name, exp.Literal.number(0), alias=self.alias)
        return cohort_count.possible_sql(self.cohort, self.alias, subject_count=stored)

    def reason(self) -> str:
        cohort = self.cohort
        asked = [name for name, on in (("the diagnosis", cohort.codes), ("the age asked", cohort.low or cohort.high),
                                       ("the sex asked", cohort.sex)) if on]
        return f"how many participants have {' and '.join(asked)} is not recorded"


class AgeText(str, Enum):
    """What the dataset's own text says about the ages a count asks for."""
    NAMED = "named"      # it names the asked age group ("children")
    SILENT = "silent"    # it names no age group
    OTHER = "other"      # it names only groups outside the asked ages ("older adults")


# Hand-set, not measured: SILENT keeps the probable default, NAMED is the
# measured score of an age group named in the text (fields/age/evidence.py).
# OTHER stays listed, last: a dataset can have more age groups than its
# README names.
AGE_TEXT_SCORES = {AgeText.NAMED: 0.53, AgeText.SILENT: 0.4, AgeText.OTHER: 0.15}


@dataclass(frozen=True)
class ProbableParticipantsNotCountedAgeTextEvidence(ProbableParticipantsNotCountedEvidence):
    """ProbableParticipantsNotCountedEvidence for a count with an age, split by
    what the dataset's own text says about ages (*said*). Only the order
    changes: every split keeps the datasets the count kept."""
    # The text decides which of the three holds; one group, so the score is
    # that of the one that holds (ClauseEvidence.score_sql).
    source: Source = dataclasses.field(default=Source.TEXT, kw_only=True)
    said: AgeText = dataclasses.field(default=AgeText.SILENT, kw_only=True)
    asked_words: Tuple[str, ...] = dataclasses.field(default=(), kw_only=True)
    other_words: Tuple[str, ...] = dataclasses.field(default=(), kw_only=True)

    def sql(self) -> Optional[str]:
        named = query.sql(dataset_text.mentions(self.asked_words, alias=self.alias))
        other = (query.sql(dataset_text.mentions(self.other_words, alias=self.alias))
                 if self.other_words else "FALSE")
        text = {AgeText.NAMED: named,
                AgeText.SILENT: f"NOT ({named}) AND NOT ({other})",
                AgeText.OTHER: f"NOT ({named}) AND ({other})"}[self.said]
        return f"({super().sql()}) AND ({text})"

    def score(self) -> float:
        return AGE_TEXT_SCORES[self.said]

    def reason(self) -> str:
        said = {AgeText.NAMED: "; the title, description or README names the age group",
                AgeText.SILENT: "",
                AgeText.OTHER: "; the title, description or README names only other age groups"}[self.said]
        return super().reason() + said


def _not_counted(cohort: cohort_count.Cohort, alias: str) -> Tuple[ProbableEvidence, ...]:
    """The probable evidence of a count: split by what the text says about
    the asked ages when the count asks for one that fits an age group."""
    plain = ProbableParticipantsNotCountedEvidence(cohort, alias=alias)
    if cohort.low is None and cohort.high is None:
        return (plain,)
    low, high = AGE.clamped(cohort.low.value if cohort.low else None,
                            cohort.high.value if cohort.high else None)
    asked_words = tuple(age_group_words(low, high))
    if not asked_words:
        return (plain,)
    other_words = tuple(other_age_group_words(low, high))
    return tuple(ProbableParticipantsNotCountedAgeTextEvidence(
        cohort, alias=alias, said=said, asked_words=asked_words, other_words=other_words)
        for said in AgeText if said is not AgeText.OTHER or other_words)


def _patient_count(node, alias: str,
                   confirming: Tuple[ConfirmedEvidence, ...] = ()) -> Optional[ClauseEvidence]:
    """"At least N participants who are X" (backend/vocabulary/cohort_count.py).

    Confirmed when that many participant rows meet every criterion. Uncertain
    when the rows leave too much unrecorded to rule it out. Excluded otherwise.
    With an age asked, the dataset's own text orders the uncertain ones
    (ProbableParticipantsNotCountedAgeTextEvidence).
    """
    cohort = cohort_count.find(node)
    if cohort is None:
        return None
    return ClauseEvidence(kind="patient_count", sql=node.sql(dialect="postgres"), confirming=confirming,
                          evidence=_not_counted(cohort, alias),
                          diagnosis_alone_open=cohort_count.diagnosis_alone_open_sql(cohort, alias) if cohort.codes else None)
