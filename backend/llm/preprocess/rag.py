"""What to look up in the vocabulary for a plan, and the scored filters that come back."""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional
from cohort_count import Quantifier
from participant_codes import sex_code

from . import service_layer_imports as _services
from .cohorts import counts_person_criteria
from .plan import ParticipantAttribute, ParticipantGroup, PlanAnswer, CatalogueField, RAGRequest, ScoredFilter

log = logging.getLogger("preprocess")


# "Healthy" is not searched and not filtered: 1,331 of the 1,718 classified
# datasets include healthy participants, 175 record it as a diagnosis and
# about half say it in their text. A condition on it removed a third of the
# correct answers of the real requests that asked for healthy people.
_HEALTHY_WORDS = frozenset("""
    healthy normal control controls neurotypical typical typically developing unaffected
    nonclinical non-clinical hc td
""".split())


_PERSON_WORDS = frozenset("""
    patients patient participants participant subjects subject people person persons
    individuals individual volunteers volunteer adults adult children child humans human
    men women man woman male female males females group groups cohort sample samples and or
""".split())


def is_healthy_term(term: str) -> bool:
    """True for a participant term that only says "healthy" ("healthy controls", "normal adults")."""
    words = re.findall(r"[a-z-]+", (term or "").lower())
    return (any(w in _HEALTHY_WORDS for w in words)
            and all(w in _HEALTHY_WORDS or w in _PERSON_WORDS for w in words))


_ADULT_AGE = 18


def _participant_conditions(plan: PlanAnswer) -> List[str]:
    """Fixed SQL for the sex and age the plan asks for.

    Written here, not by the SQL model: the model wrote the same request as
    three different conditions in three runs (sex, age and diagnosis on one
    participants row; a text search for "healthy & adult"; an age test on the
    dataset), with 0, 23 and 177 results.

    "Adults" without a number is a property of the sample: it excludes only
    datasets whose recorded ages are all below 18 (most datasets record no
    ages, and 193 such datasets are correct answers of one real request).
    A stated age with a stated sex ("male, 40 years old") describes one
    person: both must hold for the same participant where the dataset lists
    ages per participant. As two separate conditions the request returned 65
    datasets instead of 18.
    """
    def number(x: float) -> str:
        return str(int(x)) if float(x).is_integer() else str(x)

    def sex_values(group: ParticipantGroup) -> Optional[str]:
        # The code the column holds for the words the plan gives ("women",
        # "F"): the vocabulary, backend/vocabulary/participant_codes.py.
        wanted = {code for v in group.terms(ParticipantAttribute.SEX) if (code := sex_code(v))}
        return f"'{next(iter(wanted))}'" if len(wanted) == 1 else None

    rows = _services.sources().participants

    def p2(where: str) -> str:
        """Some participant row (p2) of the dataset for which *where* holds."""
        return rows.any_row_text("d", where, "p2")
    # A group with a minimum counts its age and sex in its own condition
    # ("at least 40 participants over 50": cohorts.py, augment.py).
    cohorts = [g for g in plan.cohorts if not counts_person_criteria(g)]

    def low_op(groups: List[ParticipantGroup], low: float) -> str:
        # "over 50" leaves out 50 itself
        return ">" if any((a := g.age()) and a.min == low and a.min_exclusive for g in groups) else ">="

    def high_op(groups: List[ParticipantGroup], high: float) -> str:
        return "<" if any((a := g.age()) and a.max == high and a.max_exclusive for g in groups) else "<="
    all_sexes = {s for s in (sex_values(g) for g in cohorts) if s}
    lines: List[str] = []

    # One person with a stated sex and age.
    for group in cohorts:
        age = group.age()
        low, high = (age.min, age.max) if age else (None, None)
        values = sex_values(group)
        stated = (low is not None or high is not None) and not (low == _ADULT_AGE and high is None)
        if values and stated and len(all_sexes) == 1:
            per_person = " AND ".join(
                ([f"p2.age {low_op([group], low)} {number(low)}"] if low is not None else [])
                + ([f"p2.age {high_op([group], high)} {number(high)}"] if high is not None else []))
            dataset_level = " AND ".join(
                ([f"d.age_max {low_op([group], low)} {number(low)}"] if low is not None else [])
                + ([f"d.age_min {high_op([group], high)} {number(high)}"] if high is not None else []))
            return [
                f"  participant sex and age: ({p2(f'p2.sex = {values} AND {per_person}')} "
                f"OR (NOT {p2('p2.age IS NOT NULL')} "
                f"AND {p2(f'p2.sex = {values}')} AND {dataset_level}))"
            ]

    if len(all_sexes) == 1:
        values = next(iter(all_sexes))
        condition = p2(f"p2.sex = {values}")
        if any(g.quantifier is Quantifier.ALL and sex_values(g) == values for g in cohorts):
            # "Only female participants": every participant row says so. A sex
            # recorded for part of the participants is no evidence.
            condition += f" AND NOT {rows.any_row_text('d', f'(p3.sex IS NULL OR p3.sex <> {values})', 'p3')}"
        lines.append(f"  participant sex: {condition}")
    every = [g for g in cohorts if g.quantifier is Quantifier.ALL and g.age() is not None]
    if every:
        # "All participants over 60": no recorded age outside the range, and
        # some recorded age inside it (a dataset without ages is no evidence).
        lines.append("  participant age: " + _every_age_condition(every))
        return lines
    ages = [a for g in cohorts if (a := g.age())]
    lows = [a.min for a in ages if a.min is not None]
    highs = [a.max for a in ages if a.max is not None]
    low = min(lows) if lows else None
    high = max(highs) if highs else None
    said = " ".join([plan.description_search or ""]
                    + [t for g in cohorts for t in g.terms(ParticipantAttribute.DIAGNOSIS)]).lower()
    adults = (low is None and high is None and re.search(r"\badults?\b", said)) or (
        low == _ADULT_AGE and high is None)
    if adults:
        lines.append(
            f"  participant age: ({p2(f'p2.age >= {_ADULT_AGE}')} OR d.age_max >= {_ADULT_AGE} "
            f"OR (d.age_min IS NULL AND d.age_max IS NULL AND NOT {p2('p2.age IS NOT NULL')}))")
    elif low is not None and high is not None:
        lo, hi = low_op(cohorts, low), high_op(cohorts, high)
        lines.append(f"  participant age: ({p2(f'p2.age {lo} {number(low)} AND p2.age {hi} {number(high)}')} "
                     f"OR (d.age_min {hi} {number(high)} AND d.age_max {lo} {number(low)}))")
    elif low is not None:
        lo = low_op(cohorts, low)
        lines.append(f"  participant age: ({p2(f'p2.age {lo} {number(low)}')} OR d.age_max {lo} {number(low)})")
    elif high is not None:
        hi = high_op(cohorts, high)
        lines.append(f"  participant age: ({p2(f'p2.age {hi} {number(high)}')} OR d.age_min {hi} {number(high)})")
    return lines


def _every_age_condition(groups: List[ParticipantGroup]) -> str:
    """Every participant's recorded age lies in the range of the groups (the
    narrowest one when several give one), and at least one age is recorded;
    the dataset's age range (d.age_min, d.age_max) for datasets without ages
    per participant."""
    def number(x: float) -> str:
        return str(int(x)) if float(x).is_integer() else str(x)

    ages = [a for g in groups if (a := g.age())]
    lows = [a.min for a in ages if a.min is not None]
    highs = [a.max for a in ages if a.max is not None]
    low, high = (max(lows) if lows else None), (min(highs) if highs else None)
    # "all over 50": an age of 50 is outside too
    low_out = any(a.min == low and a.min_exclusive for a in ages)
    high_out = any(a.max == high and a.max_exclusive for a in ages)
    outside = " OR ".join(([f"p3.age {'<=' if low_out else '<'} {number(low)}"] if low is not None else [])
                          + ([f"p3.age {'>=' if high_out else '>'} {number(high)}"] if high is not None else []))
    dataset = " AND ".join(([f"d.age_min {'>' if low_out else '>='} {number(low)}"] if low is not None else [])
                           + ([f"d.age_max {'<' if high_out else '<='} {number(high)}"] if high is not None else []))
    rows = _services.sources().participants
    some_age = rows.any_row_text("d", "p2.age IS NOT NULL", "p2")
    return (f"(({some_age} AND NOT {rows.any_row_text('d', f'({outside})', 'p3')}) "
            f"OR (NOT {some_age} AND {dataset}))")


def build_rag_requests(plan: PlanAnswer) -> List[RAGRequest]:
    """
    Derive the full list of RAGRequests from a PlanAnswer.

    Scan terms from all ScanRequirements are collected into a single
    RAGRequest without a field.  The retriever handles multi-field
    lookup (datatype + suffix + task) for these terms.

    Diagnosis, author, funding and institution terms get one RAGRequest
    per field.
    """
    requests: Dict[Optional[CatalogueField], RAGRequest] = {}

    def _merge(field: Optional[CatalogueField], terms: List[str]) -> None:
        if not terms:
            return
        if field not in requests:
            requests[field] = RAGRequest(field=field, terms=list(terms))
        else:
            for t in terms:
                if t not in requests[field].terms:
                    requests[field].terms.append(t)

    # Scan requirements → single SCAN request (multi-field RAG)
    all_scan_terms: List[str] = []
    for sr in plan.scan_requirements:
        all_scan_terms.extend(sr.scan_terms)
    _merge(None, all_scan_terms)

    # Participant groups — strip generic demographic words before RAG resolution
    # so that "participants" never resolves to unknown_diagnosis
    # "patients" is no generic word: it is any diagnosis (value_mappings.yaml, patient).
    generic_words = {
        "participants", "participant",
        "subjects", "subject", "people", "person",
        "individuals", "individual", "volunteers", "volunteer",
        "adults", "adult", "children", "child",
        "healthy", "normal",
    }
    def real_diagnoses(terms: List[str]) -> List[str]:
        return [t for t in terms if t and t.strip() and t.lower().strip() not in generic_words
                and not is_healthy_term(t)]

    for grp in plan.cohorts:
        _merge(CatalogueField.DIAGNOSIS, real_diagnoses(grp.terms(ParticipantAttribute.DIAGNOSIS)))
    # Excluded diagnoses resolve like asked ones: the exclusion is the
    # negation of the same condition (backend/vocabulary/criteria.py without_diagnosis).
    # A group with quantifier none and more than a diagnosis ("no epilepsy
    # patients over 60") is not resolved: the SQL model writes it from words
    # (augment._excluded_group_lines).
    _merge(CatalogueField.DIAGNOSIS, real_diagnoses(plan.plain_excluded_diagnoses))

    # Dataset-level text fields
    _merge(CatalogueField.AUTHOR,  plan.author_names)
    _merge(CatalogueField.FUNDING, plan.funding_terms)
    _merge(CatalogueField.INSTITUTION, plan.institution_terms + plan.excluded_institution_terms)

    return list(requests.values())



def _build_scored_filters(
    rag_results: Dict[CatalogueField, Dict[str, List[str]]],
    scores: Dict[CatalogueField, Dict[str, float]],
) -> List[ScoredFilter]:
    """Flatten RAG results + scores into per-(field, code) ScoredFilters.

    Codes are taken from rag_results (already DB-pruned, so DB-miss codes are
    excluded automatically). Only fields that map to a DB column are kept.
    Returns [] when no scores were captured (e.g. an older retriever without the
    *_scored methods) so downstream ranking degrades gracefully.
    """
    if not scores:
        return []
    out: List[ScoredFilter] = []
    seen: set[tuple[CatalogueField, str]] = set()
    for field, term_map in rag_results.items():
        # Only concept codes are scored (columns of files and participants);
        # author, funding and institution are names on bids_datasets.
        if field not in _services.fields().CONCEPT_FIELDS:
            continue
        field_scores = scores.get(field, {})
        for codes in term_map.values():
            for code in codes:
                if (field, code) in seen:
                    continue
                seen.add((field, code))
                out.append(
                    ScoredFilter(field=field, code=code,
                                 score=field_scores.get(code, 1.0))
                )
    return out
