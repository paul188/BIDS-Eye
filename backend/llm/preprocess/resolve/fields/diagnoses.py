"""Diagnoses: what the participants have ("schizophrenia", "Lewy body dementia").

A diagnosis becomes an EXISTS on the coded participant rows OR its words in
the short text fields, because most datasets about a disease have no
diagnosis rows:
    diagnosis: (EXISTS (... p.diagnosis IN ('schizophrenia_spectrum'))
                OR text_match('schizophrenia', 'short'))

Unlike the other fields, the asked diagnoses share one line: their codes
form one IN list. Several participant groups that must all be present
("schizophrenia patients and healthy controls") get one line each
(line_groups). An asked diagnosis the vocabulary does not know gets no line
here: the VOCABULARY MISS block searches it.

An excluded diagnosis gets a line per term, the negation of the condition a
request for it uses. A dataset that records no diagnosis passes: what is not
stated is not there (backend/vocabulary/conditions/criteria.py Criterion.default). A
README mention alone does not exclude. A term the vocabulary does not know
is excluded by its words in the short fields.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from vocabulary.conditions.criteria import without_diagnosis
from sqlglot import exp
from vocabulary.text_search.text_terms import MODE_ALL, MODE_SHORT, diagnosis_alternatives, diagnosis_qualifier

from ...filters import FilterKind, FilterLine
from ...plan import ParticipantAttribute, PlanAnswer, CatalogueField, CodesByField
from ..rag import is_healthy_term
from ..sql_writer import Condition, SqlWriter
from .base import SearchField, term_key


def line_groups(plan: PlanAnswer, term_to_codes: Dict[str, List[str]]
                ) -> List[Tuple[Optional[Tuple[int, int]], Dict[str, List[str]]]]:
    """The asked diagnosis lines: ((group, number of groups) or None, terms).

    One line for all diagnoses, except when the plan asks for several groups
    that must all be present ("schizophrenia patients and healthy controls"):
    then one line per group. A single IN list over both groups would also
    accept a dataset with only one of them. The lines of the block are ANDed
    by the SQL stage, so separate lines keep the AND between the groups.
    """
    everything: List[Tuple[Optional[Tuple[int, int]], Dict[str, List[str]]]] = [(None, term_to_codes)]
    if plan.group_operator != "AND":
        return everything
    by_key = {term.strip().casefold(): term for term in term_to_codes}
    per_group: List[Dict[str, List[str]]] = []
    for group in plan.cohorts:
        terms = {by_key[t.strip().casefold()]: term_to_codes[by_key[t.strip().casefold()]]
                 for t in group.terms(ParticipantAttribute.DIAGNOSIS) if t.strip().casefold() in by_key}
        if any(terms.values()):
            per_group.append(terms)
    grouped = {term for terms in per_group for term in terms}
    if len(per_group) < 2 or grouped != set(term_to_codes):
        return everything   # one group, or a term no group owns: as before
    return [((i, len(per_group)), terms) for i, terms in enumerate(per_group, 1)]


def codes_condition(term_to_codes: Dict[str, List[str]], qualifier: List[str],
                    sql: SqlWriter) -> Condition:
    """The diagnosis filter for some terms: coded rows OR the words in the short fields.

    With *qualifier* (text_terms.diagnosis_qualifier) the dataset text must
    also hold those words: "Lewy body dementia" keeps the dementia codes, but
    only for datasets that say "Lewy body".
    """
    codes = list(dict.fromkeys(c for cs in term_to_codes.values() for c in cs))
    if not codes:
        return None
    coded = sql.exists([CatalogueField.DIAGNOSIS], sql.in_list(sql.stored(CatalogueField.DIAGNOSIS), codes))
    # Structured diagnosis rows are sparse: back them up with the user's words
    # and the vocabulary synonyms in name, description and study fields.
    condition = sql.widen(coded, sql.text(diagnosis_alternatives(term_to_codes), MODE_SHORT))
    required = sql.text([" ".join(qualifier)], MODE_ALL) if qualifier else None
    return sql.all_of([condition, required])


class Diagnoses(SearchField):
    kind = FilterKind.DIAGNOSIS
    excluded_kind = FilterKind.NOT_DIAGNOSIS
    rag_field = CatalogueField.DIAGNOSIS

    def asked(self, plan: PlanAnswer) -> List[str]:
        """None: an asked diagnosis has a line only through its codes."""
        return []

    def excluded(self, plan: PlanAnswer) -> List[str]:
        return list(plan.plain_excluded_diagnoses)

    def excluded_keys(self, plan: PlanAnswer) -> Set[str]:
        """The excluded diagnosis terms, as term_key. A term a group also asks
        for stays asked: the planner contradicted itself, and a search that
        excludes what it looks for finds nothing."""
        asked = {term_key(t) for g in plan.cohorts for t in g.terms(ParticipantAttribute.DIAGNOSIS)}
        return {term_key(t) for t in plan.plain_excluded_diagnoses
                if t and t.strip() and not is_healthy_term(t)} - asked

    def condition(self, term: str, stored: List[str], sql: SqlWriter) -> Condition:
        return codes_condition({term: stored}, diagnosis_qualifier(term, stored), sql)

    def asked_lines(self, plan: PlanAnswer, resolved: CodesByField,
                    unresolved: List[str], sql: SqlWriter) -> List[FilterLine]:
        excluded = self.excluded_keys(plan)
        lines: List[FilterLine] = []
        if self.rag_field not in resolved:
            return lines
        asked = {t: cs for t, cs in resolved[self.rag_field].items() if term_key(t) not in excluded}
        for group, term_to_codes in line_groups(plan, asked):
            # A term whose codes miss one of its disease words ("Lewy body
            # dementia" → the dementia group) needs those words in the
            # dataset text; such terms get a condition of their own.
            qualifiers = {t: diagnosis_qualifier(t, cs) for t, cs in term_to_codes.items() if cs}
            if any(qualifiers.values()):
                condition = sql.any_of(codes_condition({t: term_to_codes[t]}, q, sql)
                                       for t, q in qualifiers.items())
            else:
                condition = codes_condition(term_to_codes, [], sql)
            if condition:
                lines.append(FilterLine(kind=self.kind, group=group, terms=list(term_to_codes),
                                        condition=condition))
        return lines

    def excluded_lines(self, plan: PlanAnswer, resolved: CodesByField,
                       unresolved: List[str], sql: SqlWriter) -> List[FilterLine]:
        excluded = self.excluded_keys(plan)
        if not excluded:
            return []
        conditions: Dict[str, exp.Expr] = {}
        for term, codes in resolved.get(self.rag_field, {}).items():
            if term_key(term) not in excluded or not codes:
                continue
            stated = self.condition(term, codes, sql)
            if stated:
                conditions.setdefault(term, stated)
        for term in unresolved:
            text = sql.text([term], MODE_SHORT)
            if term_key(term) in excluded and text:
                conditions.setdefault(term, text)
        return [FilterLine(kind=FilterKind.NOT_DIAGNOSIS, terms=[term], condition=without_diagnosis(stated))
                for term, stated in conditions.items()]

    def unresolved_left(self, plan: PlanAnswer, unresolved: List[str]) -> List[str]:
        """The asked ones: an excluded term is excluded by its words above."""
        excluded = self.excluded_keys(plan)
        return [t for t in unresolved if term_key(t) not in excluded]
