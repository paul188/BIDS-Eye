"""What to look up in the vocabulary for a plan, and the scored filters that come back."""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional
from participant_codes import sex_code
from services.schema.fields import CONCEPT_FIELDS

from .cohorts import counts_person_criteria
from .plan import ParticipantGroup, PlanAnswer, RAGField, RAGRequest, ScoredFilter
from .sql_writer import SqlWriter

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
    sql = SqlWriter()

    def sex_of(group: ParticipantGroup) -> Optional[str]:
        # The code the column holds for the words the plan gives ("women",
        # "F"): the vocabulary, backend/vocabulary/participant_codes.py.
        wanted = {code for v in group.sex if (code := sex_code(v))}
        return next(iter(wanted)) if len(wanted) == 1 else None

    def p2(where: Optional[str]) -> str:
        """Some participant row (p2) of the dataset for which *where* holds."""
        return sql.any_participant(where, "p2")
    # A group with a minimum counts its age and sex in its own condition
    # ("at least 40 participants over 50": cohorts.py, augment.py).
    cohorts = [g for g in plan.cohorts if not counts_person_criteria(g)]

    def low_op(groups: List[ParticipantGroup], low: float) -> str:
        # "over 50" leaves out 50 itself
        return ">" if any(g.age_min == low and g.age_min_exclusive for g in groups) else ">="

    def high_op(groups: List[ParticipantGroup], high: float) -> str:
        return "<" if any(g.age_max == high and g.age_max_exclusive for g in groups) else "<="
    all_sexes = {s for s in (sex_of(g) for g in cohorts) if s}
    lines: List[str] = []

    # One person with a stated sex and age.
    for group in cohorts:
        low, high = group.age_min, group.age_max
        code = sex_of(group)
        stated = (low is not None or high is not None) and not (low == _ADULT_AGE and high is None)
        if code and stated and len(all_sexes) == 1:
            per_person = ([sql.compare("p2.age", low_op([group], low), low)] if low is not None else []) + (
                [sql.compare("p2.age", high_op([group], high), high)] if high is not None else [])
            dataset_level = ([sql.compare("d.age_max", low_op([group], low), low)] if low is not None else []) + (
                [sql.compare("d.age_min", high_op([group], high), high)] if high is not None else [])
            sex = sql.is_one_of("p2.sex", [code])
            return [
                "  participant sex and age: " + sql.widen(
                    p2(sql.conjunction([sex, *per_person])),
                    sql.all_of([sql.negate(p2(sql.is_not_null("p2.age"))), p2(sex), *dataset_level]))
            ]

    if len(all_sexes) == 1:
        code = next(iter(all_sexes))
        condition = p2(sql.is_one_of("p2.sex", [code]))
        if any(g.quantifier == "all" and sex_of(g) == code for g in cohorts):
            # "Only female participants": every participant row says so. A sex
            # recorded for part of the participants is no evidence.
            other_sex = sql.any_of([sql.is_null("p3.sex"), sql.not_equal("p3.sex", code)])
            condition = sql.conjunction([condition, sql.negate(sql.any_participant(other_sex, "p3"))]) or condition
        lines.append(f"  participant sex: {condition}")
    every = [g for g in cohorts if g.quantifier == "all"
             and (g.age_min is not None or g.age_max is not None)]
    if every:
        # "All participants over 60": no recorded age outside the range, and
        # some recorded age inside it (a dataset without ages is no evidence).
        every_condition = _every_age_condition(every, sql)
        if every_condition:
            lines.append(f"  participant age: {every_condition}")
        return lines
    lows = [g.age_min for g in cohorts if g.age_min is not None]
    highs = [g.age_max for g in cohorts if g.age_max is not None]
    low = min(lows) if lows else None
    high = max(highs) if highs else None
    said = " ".join([plan.description_search or ""]
                    + [t for g in cohorts for t in g.diagnosis_terms]).lower()
    adults = (low is None and high is None and re.search(r"\badults?\b", said)) or (
        low == _ADULT_AGE and high is None)
    age: Optional[str] = None
    if adults:
        age = sql.any_of([
            p2(sql.compare("p2.age", ">=", _ADULT_AGE)),
            sql.compare("d.age_max", ">=", _ADULT_AGE),
            sql.all_of([sql.is_null("d.age_min"), sql.is_null("d.age_max"),
                        sql.negate(p2(sql.is_not_null("p2.age")))]),
        ])
    elif low is not None and high is not None:
        lo, hi = low_op(cohorts, low), high_op(cohorts, high)
        age = sql.any_of([
            p2(sql.conjunction([sql.compare("p2.age", lo, low), sql.compare("p2.age", hi, high)])),
            sql.all_of([sql.compare("d.age_min", hi, high), sql.compare("d.age_max", lo, low)]),
        ])
    elif low is not None:
        lo = low_op(cohorts, low)
        age = sql.any_of([p2(sql.compare("p2.age", lo, low)), sql.compare("d.age_max", lo, low)])
    elif high is not None:
        hi = high_op(cohorts, high)
        age = sql.any_of([p2(sql.compare("p2.age", hi, high)), sql.compare("d.age_min", hi, high)])
    if age:
        lines.append(f"  participant age: {age}")
    return lines


def _every_age_condition(groups: List[ParticipantGroup], sql: SqlWriter) -> Optional[str]:
    """Every participant's recorded age lies in the range of the groups (the
    narrowest one when several give one), and at least one age is recorded;
    the dataset's age range (d.age_min, d.age_max) for datasets without ages
    per participant."""
    lows = [g.age_min for g in groups if g.age_min is not None]
    highs = [g.age_max for g in groups if g.age_max is not None]
    low, high = (max(lows) if lows else None), (min(highs) if highs else None)
    # "all over 50": an age of 50 is outside too
    low_out = any(g.age_min == low and g.age_min_exclusive for g in groups)
    high_out = any(g.age_max == high and g.age_max_exclusive for g in groups)
    outside = sql.disjunction(
        ([sql.compare("p3.age", "<=" if low_out else "<", low)] if low is not None else [])
        + ([sql.compare("p3.age", ">=" if high_out else ">", high)] if high is not None else []))
    dataset = ([sql.compare("d.age_min", ">" if low_out else ">=", low)] if low is not None else []) + (
        [sql.compare("d.age_max", "<" if high_out else "<=", high)] if high is not None else [])
    if not outside:
        return None   # no age bound: the callers pass groups with one
    some_age = sql.any_participant(sql.is_not_null("p2.age"), "p2")
    return sql.any_of([
        sql.all_of([some_age, sql.negate(sql.any_participant(sql.group(outside), "p3"))]),
        sql.all_of([sql.negate(some_age), *dataset]),
    ])


def build_rag_requests(plan: PlanAnswer) -> List[RAGRequest]:
    """
    Derive the full list of RAGRequests from a PlanAnswer.

    Scan terms from all ScanRequirements are collected into a single
    RAGRequest with field=RAGField.SCAN.  The retriever handles multi-field
    lookup (datatype + suffix + task) for these terms.

    Diagnosis, author, funding and institution terms get one RAGRequest
    per field.
    """
    requests: Dict[RAGField, RAGRequest] = {}

    def _merge(field: RAGField, terms: List[str]) -> None:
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
    _merge(RAGField.SCAN, all_scan_terms)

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
        _merge(RAGField.DIAGNOSIS, real_diagnoses(grp.diagnosis_terms))
    # Excluded diagnoses resolve like asked ones: the exclusion is the
    # negation of the same condition (backend/vocabulary/criteria.py without_diagnosis).
    # A group with quantifier none and more than a diagnosis ("no epilepsy
    # patients over 60") is not resolved: the SQL model writes it from words
    # (augment._excluded_group_lines).
    _merge(RAGField.DIAGNOSIS, real_diagnoses(plan.excluded_diagnosis_terms))

    # Dataset-level text fields
    _merge(RAGField.AUTHOR,  plan.author_names)
    _merge(RAGField.FUNDING, plan.funding_terms)
    _merge(RAGField.INSTITUTION, plan.institution_terms + plan.excluded_institution_terms)

    return list(requests.values())



def _build_scored_filters(
    rag_results: Dict[str, Dict[str, List[str]]],
    scores: Dict[str, Dict[str, float]],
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
    seen: set[tuple[str, str]] = set()
    for field, term_map in rag_results.items():
        # Only concept codes are scored (columns of files and participants);
        # author, funding and institution are names on bids_datasets.
        if field not in CONCEPT_FIELDS:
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
