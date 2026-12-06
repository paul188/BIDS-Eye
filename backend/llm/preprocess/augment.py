"""The plan with RAG results: filter lines and the augmented question (augment_with_rag)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Collection, Dict, List, NamedTuple, Optional, Sequence, Tuple
from join_registry import (
    build_join_context_block as _build_join_context_block,
    check_contradictions as _check_contradictions,
)
from text_terms import (
    MODE_ALL as _MODE_ALL,
    MODE_ALSO as _MODE_ALSO,
    MODE_LOOSE as _MODE_LOOSE,
    format_text_match as _format_text_match,
)
from cohort_count import placeholder as _participants_placeholder
import text_formula as _text_formula
from sql_text import contains_pattern as _contains_pattern
from criteria import species_condition as _species_condition
from text_evidence import study_designs as _study_designs
from criteria import normalise_age_groups as _normalise_age_groups, age_condition as _age_condition, \
    age_group_label as _age_group_label

from . import catalogue as _catalogue
from .fields import ALL_FIELDS, DIAGNOSES, OWN_LINE_RAG_FIELDS, SCANS, SEARCH_FIELDS
from .fields.scans import SCAN_FIELD_NAMES as _SCAN_FIELD_NAMES
from .fields.base import term_key as _term_key
from .cohorts import counted_cohort, counts_person_criteria, sex_of
from .plan import AugmentedQueryPlan, CheckedPlan, ParticipantAttribute, PlanAnswer, RAGField, ResolvedTerms, ResolvedTopic, ScoredFilter
from .rag import _HEALTHY_WORDS, _build_scored_filters, _is_healthy_term, _participant_conditions

log = logging.getLogger("preprocess")

_OWN_LINE_FIELD_NAMES = frozenset(f.value for f in OWN_LINE_RAG_FIELDS)


def augment_with_rag(
    plan: CheckedPlan,
    rag_results: Dict[str, Dict[str, List[str]]],
    unresolved_terms: Optional[Dict[str, List[str]]] = None,
    db_miss_terms: Optional[Dict[str, List[str]]] = None,
    scores: Optional[Dict[str, Dict[str, float]]] = None,
    available_columns: Collection[str] = (),
    topics: Optional[List[ResolvedTopic]] = None,
) -> AugmentedQueryPlan:
    """
    Combine a CheckedPlan with RAG results to produce an AugmentedQueryPlan.

    Parameters
    ----------
    plan             : output of create_query_plan()
    rag_results      : {field: {term: [canonical_code, ...]}}
                       e.g. {"diagnosis": {"schizophrenia": ["schizophrenia_spectrum"]},
                              "datatype":  {"fMRI": ["func"]},
                              "suffix":    {"fMRI": ["bold"]}}
    unresolved_terms : {field: [term, ...]} for terms that RAG could not map.
                       These are surfaced as an anti-ILIKE warning in the augmented
                       question so the SQL model does not fall back to broken text
                       searches on canonical-code columns.
    db_miss_terms    : {field: [code, ...]} for codes that resolved in the YAML
                       vocabulary but have zero rows in the live database.  These
                       are emitted as a DB_MISS warning so the SQL model omits
                       those filters rather than generating always-false EXISTS.

    Returns
    -------
    AugmentedQueryPlan  ready to pass to the SQL generation LLM
    """
    resolved: List[ResolvedTerms] = []
    for field_str, term_map in rag_results.items():
        try:
            field = RAGField(field_str)
        except ValueError:
            continue
        if field == RAGField.SCAN:
            continue  # SCAN is internal; resolved results use specific field names
        resolved.append(ResolvedTerms(field=field, term_to_codes=term_map))

    topics = list(topics or [])
    # An excluded scan must not move datasets up.
    excluded_scans = SCANS.excluded_keys(plan)
    scored_filters = _build_scored_filters(
        {field: {term: codes for term, codes in term_map.items()
                 if field not in _SCAN_FIELD_NAMES or _term_key(term) not in excluded_scans}
         for field, term_map in rag_results.items()},
        scores or {})
    seen = {(f.field, f.code) for f in scored_filters}
    for topic in topics:
        for code in topic.codes:
            if ("task", code) not in seen:
                seen.add(("task", code))
                scored_filters.append(
                    ScoredFilter(field="task", code=code, score=topic.scores.get(code, 1.0)))

    question = _build_augmented_question(
        plan, resolved, unresolved_terms, db_miss_terms, available_columns, topics)
    return AugmentedQueryPlan(
        plan=plan,
        resolved=resolved,
        scored_filters=scored_filters,
        topics=topics,
        augmented_question=question.text,
        unmatched_text=question.unmatched_text,
    )


_BYTES_PER_GB = 1024 ** 3


def _publish_condition(plan: PlanAnswer, available_columns: Collection[str]) -> Optional[str]:
    """SQL condition on d.publish_date for the plan's publication dates; None
    without one, or when the database does not fill the column."""
    if "publish_date" not in available_columns:
        return None
    return _catalogue.sources().dataset_columns.published_text(
        within_months=plan.published_within_months, from_year=plan.published_from_year,
        to_year=plan.published_to_year)


def _size_conditions(plan: PlanAnswer) -> List[str]:
    """SQL conditions on d.size_bytes for the size limits in the plan."""
    conds: List[str] = []
    if plan.max_size_gb is not None and plan.max_size_gb > 0:
        conds.append(f"d.size_bytes <= {int(plan.max_size_gb * _BYTES_PER_GB)}")
    if plan.min_size_gb is not None and plan.min_size_gb > 0:
        conds.append(f"d.size_bytes >= {int(plan.min_size_gb * _BYTES_PER_GB)}")
    return conds


# Words that describe a request, not a dataset: a text search for them empties
# the result ("standard & manner" matched 17 of 1,721 datasets and removed 975
# of 986 correct answers of one real request).
_REQUEST_WORDS = frozenset("""
    standard manner simple very trivial non-trivial nontrivial complex easy good great nice
    suitable useful appropriate sufficient enough complete completely comprehensive
    available included including provided labeled labelled annotated documented public
    benchmark benchmarking
    publication paper reports reported reporting results that which with have has containing
    contains format formatted dataset datasets data collection collections looking need want
    similar like ideally preferably possible
    analyse analyze analyses analyzes analysing analyzing analysed analyzed analysis specifically
    bids bids-valid bids-compliant valid compliant raw
""".split())


# Request words that are also part of what datasets study: "deep brain
# stimulation", "reward learning", "cognitive training", "sleep quality",
# "eyes open", "free recall", "basic emotions". Dropped only when no
# neighbouring word is content ("for training", "open dataset").
_AMBIGUOUS_REQUEST_WORDS = frozenset("""
    machine learning deep training train classification classify quality open free basic
""".split())


# Whole wish phrases, cut out before single words are looked at.
_REQUEST_PHRASES_RE = re.compile(
    r"\b(?:machine[ -]learning|deep[ -]learning|high[ -]quality|good[ -]quality|open[ -]access|"
    r"open[ -]source|freely available|free to use|publicly available|raw (?:or|and) processed)\b",
    re.IGNORECASE,
)


_FUNCTION_WORDS = frozenset("a an and as at by for from in of on or the to".split())


def _without_phrases(text: str, phrases: Sequence[str]) -> str:
    """*text* with every phrase of *phrases* cut out (case-insensitive)."""
    for phrase in sorted((p.strip() for p in phrases if p and p.strip()), key=len, reverse=True):
        text = re.sub(re.escape(phrase), " ", text, flags=re.IGNORECASE)
    return " ".join(text.split())


_MIN_TEXT_MATCHES = 3


def _matches_too_few(text: str) -> bool:
    """True when fewer than _MIN_TEXT_MATCHES datasets contain every word of *text*.

    False when the catalogue cannot be asked (no database): the condition is
    then kept, as before.
    """
    try:
        tsquery = _catalogue.tsquery()
    except ImportError:
        return False
    counts = tsquery.count_matches([text], _MODE_ALL)
    return bool(counts) and counts[0] is not None and counts[0] < _MIN_TEXT_MATCHES


def _formula_matches_too_few(part: "_text_formula.Node") -> bool:
    """True when fewer than _MIN_TEXT_MATCHES datasets match *part* of a description formula.

    An OR of phrases counts each phrase and adds the counts (an upper bound of
    the datasets matching any). A part that is no plain text search (one with
    a NOT inside) is never too few.
    """
    alternatives = _text_formula.alternatives(part)
    if not alternatives:
        return False
    if len(alternatives) == 1:
        return _matches_too_few(alternatives[0])
    try:
        tsquery = _catalogue.tsquery()
    except ImportError:
        return False
    counts = tsquery.count_matches(alternatives, _MODE_ALL)
    if not counts or any(c is None for c in counts):
        return False
    return sum(counts) < _MIN_TEXT_MATCHES


def _content_words(text: str) -> str:
    """*text* without the words that describe the request (see _REQUEST_WORDS).

    A word of _AMBIGUOUS_REQUEST_WORDS stays when a neighbour is content:
    "deep brain stimulation" keeps "deep", "open data, classification" is "".
    """
    words = _REQUEST_PHRASES_RE.sub(" ", text).split()
    bare = [w.lower().strip(".,;:()'\"") for w in words]

    def content(i: int) -> bool:
        return (0 <= i < len(bare) and bare[i] not in _REQUEST_WORDS
                and bare[i] not in _AMBIGUOUS_REQUEST_WORDS and bare[i] not in _FUNCTION_WORDS)

    kept = [
        word for i, word in enumerate(words)
        if bare[i] not in _REQUEST_WORDS
        and (bare[i] not in _AMBIGUOUS_REQUEST_WORDS or content(i - 1) or content(i + 1))
    ]
    return " ".join(kept)


# Words around an age group in "datasets with children", "data from kids".
_AGE_FILLER_WORDS = frozenset((
    "datasets", "dataset", "data", "recordings", "recording", "studies", "study", "research",
    "participants", "participant", "subjects", "subject", "people", "population", "populations",
    "samples", "sample", "cohort", "cohorts", "find", "show", "me", "that", "which", "with",
    "from", "of", "in", "on", "all", "any", "the", "and", "or", "aged", "group", "groups",
))


def _age_groups_only(description_search: Optional[str]) -> Optional[List[str]]:
    """The age groups, when *description_search* names nothing else ("pediatric", "kids")."""
    text = (description_search or "").lower().replace("_", " ")
    words = [w for w in re.findall(r"[a-z]+(?:-[a-z]+)*", text) if w not in _AGE_FILLER_WORDS]
    if not words:
        return None
    # The whole phrase ("older adults"), or every word on its own ("kids, teenagers").
    whole = _normalise_age_groups([" ".join(words)])
    if whole:
        return whole
    if all(_normalise_age_groups([w]) for w in words):
        return _normalise_age_groups(words)
    return None


_SPECIES_ONLY_RE = re.compile(
    r"\s*(?:(?:non[- ]?human|humans?|homo sapiens|animals?|rodents?|rats?|mouse|mice|murine|monkeys?|macaques?|macaca|rhesus|"
    r"baboons?|marmosets?|capuchins?|cynomolgus|lemurs?|primates?|nhps?|pigs?|swine|sheep|dogs?|canine|cats?|"
    r"ferrets?|bats?|birds?|pigeons?|songbirds?|zebra ?finch(?:es)?|zebrafish|species|"
    # words around the species in "datasets that contain monkeys", "data from rats"
    r"datasets?|data|recordings?|studies|study|research|experiments?|models?|subjects?|"
    r"find|show|me|that|which|contain(?:s|ing)?|with|from|of|in|on|all|any|the|and|or|,)\s*)+",
    re.IGNORECASE,
)


def _study_structure_condition(plan: PlanAnswer, available_columns: Collection[str]) -> Optional[str]:
    """The study-design filter: the uploader's choice on OpenNeuro first.

    d.study_longitudinal holds what the uploader picked ('Longitudinal',
    'Cross-Sectional', 'Other' …; NULL for about half). Without it the search
    looked for the word in the README only and missed 89 of the 126 datasets
    labelled 'Longitudinal'. A dataset without a label, or with a label that
    does not contradict the design, still counts when its text names the
    design; one labelled with the other design does not ("part of a
    longitudinal cohort" in a cross-sectional dataset).

    The label guard is its own AND part: the uncertain tier widens a text
    condition with paper evidence by OR-ing it to the whole condition, and a
    guard inside the OR let a dataset labelled 'Cross-Sectional' in through
    its paper (ds006670). Labels naming both designs ('Longitudinal with
    Cross-sectional groups') pass either question.
    """
    if not plan.study_structure:
        return None
    designs = _study_designs()
    design = designs.get(plan.study_structure)
    if design is None:
        log.warning("Study design %r not in the vocabulary: no design filter", plan.study_structure)
        return None
    text = _format_text_match(list(design.text_words))
    if "study_longitudinal" not in available_columns:
        return text
    own = _label_names(design.label_words)
    others = [word for name, other in designs.items() if name != plan.study_structure
              for word in other.label_words]
    if not others:
        return f"({own} OR {text})"
    return f"(NOT ({_label_names(others)} AND NOT {own}) AND ({own} OR {text}))"


def _label_names(words: Sequence[str]) -> str:
    """The uploader's design label contains one of *words*."""
    parts = [f"COALESCE(d.study_longitudinal, '') ILIKE {_contains_pattern(word)}" for word in words]
    return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"


def _names_only_a_design(text: str) -> bool:
    """*text* only names a study design (text_evidence.study_designs request_words)."""
    def norm(words: str) -> str:
        return " ".join(words.lower().replace("-", " ").split())
    return norm(text) in {norm(word) for design in _study_designs().values() for word in design.request_words}


def _excluded_group_lines(plan: PlanAnswer) -> List[str]:
    """One line per group with quantifier none that is more than a diagnosis
    ("no left-handed participants", "no epilepsy patients over 60").

    No fixed SQL exists for these yet: the line describes the participants in
    words for the SQL model, and the compiler declines it (its label is no
    complete condition).
    """
    lines = []
    for group in plan.excluded_groups():
        parts = []
        for c in group.criteria:
            if c.attribute == ParticipantAttribute.AGE:
                bounds = ([f"age >= {c.min:g}"] if c.min is not None else []) + (
                    [f"age <= {c.max:g}"] if c.max is not None else [])
                parts.append(" AND ".join(bounds) or "age recorded")
            else:
                words = " or ".join(repr(t) for t in c.terms)
                parts.append(f"{c.attribute.value} {words}")
        if parts:
            lines.append("  no participant (write this condition: no row of bids_participants "
                         "of the dataset has all of these): " + "; ".join(parts))
    return lines


class AugmentedQuestion(NamedTuple):
    """What _build_augmented_question writes."""
    text: str
    # The description phrases left out because too few datasets say them
    # (AugmentedQueryPlan.unmatched_text).
    unmatched_text: List[str]


@dataclass(frozen=True)
class _DatasetConditions:
    """The conditions on the dataset row and on who the participants are."""
    name_pattern: Optional[str]
    size: List[str]
    publish: Optional[str]
    design: Optional[str]
    species: Optional[str]
    age: Optional[str]
    age_codes: List[str]
    # Age groups the planner left in description_search ("children").
    description_age_groups: Optional[List[str]]
    participant_lines: List[str]


def _dataset_conditions(plan: PlanAnswer, available_columns: Collection[str]) -> _DatasetConditions:
    """The dataset and participant conditions of *plan*; a column not in
    *available_columns* gets no condition."""
    participant_lines = _participant_conditions(plan)
    species = _species_condition(plan.species, "species" in available_columns)
    counted_sex = any(sex_of(g) for g in plan.groups if counts_person_criteria(g))
    if not plan.species and (counted_sex or any(line.lstrip().startswith("participant sex")
                                                for line in participant_lines)):
        # Participants of a sex are people unless the plan names a species:
        # "only female participants" returned female mice, rats, sheep and
        # macaques (gold request qx09: 5 of 41 results).
        species = _species_condition(["human"], "species" in available_columns)
    # An age group the planner left in description_search ("children") is the
    # age filter too, not the word "children" in the text.
    description_age_groups = _age_groups_only(plan.description_search)
    age_codes = _normalise_age_groups(list(plan.age_groups) + (description_age_groups or []))
    age = _age_condition(age_codes, "species" in available_columns)
    if age:
        # The age-group line is the complete age condition (backend/vocabulary/criteria.py).
        participant_lines = [line for line in participant_lines
                             if not line.lstrip().startswith("participant age:")]
    return _DatasetConditions(
        name_pattern=_contains_pattern(plan.name_search),
        size=_size_conditions(plan) if "size_bytes" in available_columns else [],
        publish=_publish_condition(plan, available_columns),
        design=_study_structure_condition(plan, available_columns),
        species=species,
        age=age,
        age_codes=age_codes,
        description_age_groups=description_age_groups,
        participant_lines=participant_lines,
    )


def _dataset_lines(conditions: _DatasetConditions) -> List[str]:
    """The lines of the conditions on the dataset row."""
    lines = []
    if conditions.name_pattern:
        lines.append(f"  dataset name: d.name ILIKE {conditions.name_pattern}")
    # Dataset size limit — a plain condition on bids_datasets, no EXISTS needed.
    if conditions.size:
        lines.append("  dataset size: " + " AND ".join(conditions.size))
    if conditions.publish:
        lines.append(f"  publish date: {conditions.publish}")
    if conditions.design:
        lines.append(f"  study design: {conditions.design}")
    if conditions.species:
        lines.append(f"  species (complete, no other species condition): {conditions.species}")
    if conditions.age:
        lines.append(f"  age group {_age_group_label(conditions.age_codes)} "
                     f"(complete, no other age condition): {conditions.age}")
    return lines


def _asked_diagnosis_lines(plan: PlanAnswer, resolved: List[ResolvedTerms],
                           available_columns: Collection[str]) -> List[str]:
    """The asked diagnoses; excluded ones have lines of their own (_search_field_lines)."""
    return [line for r in resolved if r.field == DIAGNOSES.rag_field
            for line in DIAGNOSES.asked_lines(plan, [r], [], available_columns)]


_CODE_LABELS = {
    RAGField.DIAGNOSIS: "diagnosis codes",
    RAGField.AUTHOR:    "author names (exact DB strings)",
    RAGField.FUNDING:   "funding sources (exact DB strings)",
}


def _code_lines(resolved: List[ResolvedTerms]) -> List[str]:
    """The codes of the fields no search field writes (author, funding)."""
    return [f"  {_CODE_LABELS.get(r.field, r.field.value)}: {', '.join(r.all_codes)}"
            for r in resolved
            if r.field.value not in _SCAN_FIELD_NAMES   # written by SCANS (fields/scans.py)
            and r.field != DIAGNOSES.rag_field          # _asked_diagnosis_lines
            and r.field not in OWN_LINE_RAG_FIELDS      # written by its search field (fields/)
            and r.all_codes]


def _contradiction_lines(plan: PlanAnswer, resolved: List[ResolvedTerms]) -> List[str]:
    """A note on asked scan and diagnosis codes that cannot occur together."""
    codes_by_field: Dict[str, List[str]] = {}
    for field_codes in SCANS.asked_codes(plan, resolved).values():
        for field, codes in field_codes.items():
            codes_by_field.setdefault(field.value, []).extend(codes)
    excluded_diagnoses = DIAGNOSES.excluded_keys(plan)
    for r in resolved:
        if r.field == RAGField.DIAGNOSIS:
            asked = [code for term, codes in r.term_to_codes.items()
                     if _term_key(term) not in excluded_diagnoses for code in codes]
            if asked:
                codes_by_field.setdefault(r.field.value, []).extend(asked)
    contradictions = _check_contradictions(codes_by_field)
    if not contradictions:
        return []
    hard = [w.message for w in contradictions if w.severity == "hard"]
    soft = [w.message for w in contradictions if w.severity == "soft"]
    parts = (["HARD CONTRADICTION — " + " | ".join(hard)] if hard else []) + (
        ["WARNING — " + " | ".join(soft)] if soft else [])
    return ["[Query note: " + " ".join(parts) + "]"]


def _topic_lines(topics: Sequence[ResolvedTopic]) -> List[str]:
    """Topics: the qualified subject as one condition (see _topic_condition)."""
    lines = []
    for topic in topics:
        if topic.condition:
            label = (topic.topic.phrase or topic.topic.typed).replace('"', "").replace("'", "")
            lines.append(f'  topic "{label}": {topic.condition}')
    return lines


def _search_field_lines(plan: PlanAnswer, resolved: List[ResolvedTerms],
                        unresolved: Dict[str, List[str]],
                        available_columns: Collection[str]) -> Tuple[List[str], Dict[str, List[str]]]:
    """The lines of institutions, locations (fields/) and excluded diagnoses,
    and the unresolved terms left for the VOCABULARY MISS note.

    Institutions and locations are a filter on the stored names, or a text
    search where none is stored: their unresolved terms are handled there.
    Excluded diagnoses the vocabulary does not know are excluded by their
    words, not searched for.
    """
    lines: List[str] = []
    handled = set()
    for search_field in SEARCH_FIELDS:
        field = search_field.rag_field
        missed = unresolved.get(field.value, []) if field is not None and field.value not in handled else []
        if field is not None:
            handled.add(field.value)
        lines.extend(search_field.lines(plan, resolved, missed, available_columns))
    unknown_diagnoses = unresolved.get(RAGField.DIAGNOSIS.value, [])
    lines.extend(DIAGNOSES.excluded_lines(plan, resolved, unknown_diagnoses, available_columns))
    left = {field: terms for field, terms in unresolved.items()
            if field not in handled and field != RAGField.DIAGNOSIS.value}
    still_unknown = DIAGNOSES.unresolved_left(plan, unknown_diagnoses)
    if still_unknown:
        left[RAGField.DIAGNOSIS.value] = still_unknown
    return lines, left


_PARTICIPANT_WORDS = frozenset({"adult", "adults", "male", "female", "males", "females", "men", "women"})
_NOT_HEALTHY_WORDS = frozenset({"typical", "developing", "control"})


def _bare_words(phrase: str) -> List[Tuple[str, str]]:
    """(word, its lower-case form without punctuation) for each content word."""
    return [(word, word.lower().strip(".,;:()'\"")) for word in _content_words(phrase).split()]


def _says_healthy(phrase: str) -> bool:
    return any(bare in _HEALTHY_WORDS and bare not in _NOT_HEALTHY_WORDS for _, bare in _bare_words(phrase))


def _searched_words(phrase: str, has_participant_lines: bool) -> str:
    """*phrase* without the words the participant lines decide."""
    return " ".join(word for word, bare in _bare_words(phrase)
                    if not (bare in _HEALTHY_WORDS and bare not in _NOT_HEALTHY_WORDS)
                    and not (has_participant_lines and bare in _PARTICIPANT_WORDS))


def _description_lines(plan: PlanAnswer, conditions: _DatasetConditions,
                       filters_besides_text: bool) -> Tuple[List[str], List[str]]:
    """The dataset text line and the not-searchable line, and the phrases
    left out because too few datasets say them.

    description_search holds the qualitative words the planner could not
    resolve to a code ("complex", "pediatric", "demanding"); it covers name,
    description, study fields and README. *filters_besides_text*: the
    question has other conditions.
    """
    description_search = plan.description_search or ""
    if conditions.design and _names_only_a_design(description_search):
        description_search = ""  # already the study-design filter, which also reads the label
    if _SPECIES_ONLY_RE.fullmatch(description_search):
        # The SQL stage filters d.species (with a title fallback); a README
        # match on top dropped mouse datasets whose README says "C57BL/6".
        description_search = ""
    if conditions.description_age_groups:
        description_search = ""  # the age-group line (backend/vocabulary/criteria.py)
    # description_search is a small formula ("drawings or art", "memory but
    # not sleep"; backend/vocabulary/text_formula.py): its phrases are cleaned one by one and
    # the operators survive, instead of "or" and "not" being dropped as words.
    formula = _text_formula.parse_formula(_without_phrases(description_search, plan.request_wishes))
    not_searched = [w for w in plan.request_wishes if w.strip()]
    # Who the participants are is decided by the participant lines, never by
    # a text search for "healthy", "adult" or "male".
    said_healthy = (any(_is_healthy_term(t) for g in plan.groups for t in g.diagnosis_terms)
                    or any(_says_healthy(phrase) for phrase in
                           _text_formula.phrases(formula) + _text_formula.phrases(formula, positive=False)))
    has_participant_lines = bool(conditions.participant_lines)
    formula = _text_formula.map_phrases(formula, lambda phrase: _searched_words(phrase, has_participant_lines))
    if said_healthy:
        not_searched.append("healthy (most datasets include healthy participants and few record it)")
    # The words dataset authors use for the same thing ("post-mortem" for
    # "dead people"), already checked against the catalogue
    # (check_description_alternatives). With them the user's own words stay a
    # filter even when no dataset text says them. They stand for the whole
    # search, so they are used only when it is one text search: a phrase or
    # phrases joined by OR, not "memory AND NOT sleep".
    single_search = formula is not None and _text_formula.placeholder(formula) is not None
    other_words = (_format_text_match(plan.description_alternatives, _MODE_ALSO)
                   if single_search else None)
    unmatched: List[str] = []
    if formula is not None and not other_words and filters_besides_text:
        # A part no dataset text says would only empty the result as a filter.
        # A NOT part never empties it and stays. Not when the description is
        # the whole question ("bonn", "datasets with astronauts", "drawings or
        # art"): without it there is no condition left and the answer is the
        # entire catalogue; searched, it gives the few datasets that say it, or
        # an honest empty page.
        kept_parts = []
        for part in _text_formula.conjuncts(formula):
            if not isinstance(part, _text_formula.Not) and _formula_matches_too_few(part):
                unmatched.append(_text_formula.render(part))
                continue
            kept_parts.append(part)
        not_searched.extend(unmatched)
        formula = _text_formula.And(tuple(kept_parts)) if len(kept_parts) > 1 else (
            kept_parts[0] if kept_parts else None)
    lines = []
    description_match = _text_formula.compile_formula(formula)
    if description_match:
        if other_words:
            description_match = f"({description_match} OR {other_words})"
        lines.append(f"  dataset text: {description_match}")
    if not_searched:
        lines.append(
            "  not searchable (add NO condition for these): " + "; ".join(dict.fromkeys(not_searched))
        )
    return lines, unmatched


def _count_lines(plan: PlanAnswer, resolved: List[ResolvedTerms]) -> List[str]:
    """One line per group with a minimum number of participants.

    "At least N participants who are X": count the participants who meet
    every criterion of the group at once (backend/vocabulary/cohort_count.py,
    cohorts.py). The backend expands the placeholder; a dataset that does not
    record enough to count them goes to the uncertain tier instead of
    counting all its subjects. A minimum without anyone named is the size of
    the dataset: a HAVING hint on the total subject count ("datasets with at
    least 50 participants").
    """
    diagnosis_codes = {
        _term_key(term): codes
        for r in resolved if r.field == RAGField.DIAGNOSIS
        for term, codes in r.term_to_codes.items()
    }
    lines = []
    uncounted_minimums = []
    for group in plan.groups:
        codes = [code for term in group.diagnosis_terms
                 if not _is_healthy_term(term)
                 for code in diagnosis_codes.get(_term_key(term), [])]
        cohort = counted_cohort(group, codes)
        count = _participants_placeholder(cohort) if cohort else None
        if count:
            lines.append(
                f"  participants (at least {group.min_subjects} participants who meet all criteria of "
                f"the group; complete, add no other count of participants or subjects): {count}"
            )
        elif group.min_subjects is not None:
            uncounted_minimums.append(group.min_subjects)
    if uncounted_minimums:
        lines.append(
            f"  subject count: HAVING COUNT(DISTINCT o.subject) >= {max(uncounted_minimums)}"
            " [apply this HAVING clause on the outer query, not in a subquery]"
        )
    return lines


def _vocabulary_miss_note(plan: PlanAnswer, unresolved: Dict[str, List[str]]) -> Optional[str]:
    """A note on the terms RAG could not map, so the SQL model writes no
    broken text filter on a canonical-code column (diagnosis, task, datatype,
    suffix)."""
    if not unresolved:
        return None
    missing_parts = [f"{field_name}: {', '.join(repr(t) for t in terms)}"
                     for field_name, terms in unresolved.items()]
    # One 'loose' text_match() per term: the dataset must contain the
    # term's most distinctive word anywhere in its text (README included);
    # the other words only move it up in the ranking.
    text_suggestions: List[str] = []
    for terms in unresolved.values():
        for term in terms:
            suggestion = SCANS.with_alternatives(plan, term, _format_text_match([term], _MODE_LOOSE))
            if suggestion and suggestion not in text_suggestions:
                text_suggestions.append(suggestion)
    ilike_hint = " For free-text search use: " + " AND ".join(text_suggestions) if text_suggestions else ""
    return (
        "[VOCABULARY MISS — these terms are not in the known concept vocabulary: "
        + "; ".join(missing_parts)
        + ". Do NOT filter bids_participants.diagnosis or bids_objects.task/datatype/suffix "
        "for these terms — those columns store canonical codes, not free text."
        + ilike_hint + "]"
    )


def _db_miss_note(db_miss_terms: Dict[str, List[str]]) -> Optional[str]:
    """A note on codes that resolved in the vocabulary but have zero rows in
    the database: an EXISTS filter on them always returns nothing."""
    if not db_miss_terms:
        return None
    miss_parts = [f"{field_name}: {', '.join(repr(c) for c in dict.fromkeys(codes))}"
                  for field_name, codes in db_miss_terms.items()]
    return (
        "[DB MISS — resolved codes with zero rows in the database: "
        + "; ".join(miss_parts)
        + ". These terms resolve in the vocabulary but have no patient/scan data yet. "
        "Omit these codes from EXISTS filters entirely — do not include them in "
        "IN (...) lists or = comparisons. If a broader parent code is available "
        "(e.g. 'anxiety_disorder' when children like 'panic_disorder' are missing), "
        "use the parent code instead.]"
    )


def _build_augmented_question(
    plan: CheckedPlan,
    resolved: List[ResolvedTerms],
    unresolved_terms: Optional[Dict[str, List[str]]] = None,
    db_miss_terms: Optional[Dict[str, List[str]]] = None,
    available_columns: Collection[str] = (),
    topics: Sequence[ResolvedTopic] = (),
) -> AugmentedQuestion:
    """
    Inject resolved canonical codes into the natural-language summary.

    *available_columns* names the optional bids_datasets columns the database
    has populated (backend/services/database_stats/database_stats.py). A filter on a
    column that is not listed is left out rather than emitted and failing.

    Scan-related fields (datatype / suffix / task) are grouped by the source
    user term and emitted as pre-built EXISTS subqueries so the SQL model can
    copy them verbatim.  All three fields that matched the same user term
    (e.g. "fMRI" → datatype=functional_mri AND suffix=fmri_bold) are
    combined with AND inside a single EXISTS.

    A diagnosis becomes an EXISTS on the structured rows OR a text_match()
    placeholder on the short text fields, because most datasets about a
    disease have no diagnosis rows.  Free-text terms (description_search,
    unresolved vocabulary) become text_match() placeholders as well; the
    backend expands them into full-text predicates (backend/vocabulary/text_terms.py).

    Author and funding are listed as exact DB strings.
    """
    conditions = _dataset_conditions(plan, available_columns)
    # Scans (fields/scans.py) take every field's unresolved terms a list of
    # alternatives names; the search fields take their own.
    scans = SCANS.lines(plan, resolved, unresolved_terms or {}, _OWN_LINE_FIELD_NAMES)
    field_lines, unresolved = _search_field_lines(plan, resolved, scans.unresolved, available_columns)
    before_text = (
        _asked_diagnosis_lines(plan, resolved, available_columns)
        + _contradiction_lines(plan, resolved)
        + scans.asked + scans.excluded
        + _topic_lines(topics)
        + _code_lines(resolved)
        + field_lines
        + _excluded_group_lines(plan)
        + conditions.participant_lines
    )
    after_text = _dataset_lines(conditions) + _count_lines(plan, resolved)
    # Unresolved terms count too: their text filter is the only thing that
    # keeps a question like "eye tracking datasets" from returning everything.
    # "[...]" lines are notes, not filters.
    filters_besides_text = bool(unresolved) or any(
        line.startswith("  ") for line in before_text + after_text)
    # A field term that writes no line ("no healthy controls") still asks something.
    if not (filters_besides_text or plan.description_search or db_miss_terms
            or any(f.has_terms(plan) for f in ALL_FIELDS)):
        return AugmentedQuestion(plan.natural_language_summary, [])
    text_lines, unmatched = _description_lines(plan, conditions, filters_besides_text)
    notes = [note for note in (_vocabulary_miss_note(plan, unresolved), _db_miss_note(db_miss_terms or {}))
             if note]
    lines = before_text + text_lines + after_text + notes
    if not lines:
        return AugmentedQuestion(plan.natural_language_summary, unmatched)

    header = (
        "[Resolved DB filters — copy each filter expression verbatim into the SQL WHERE clause]"
    )
    join_block = _build_join_context_block()
    context = join_block + "\n\n" + header + "\n" + "\n".join(lines)
    return AugmentedQuestion(f"{context}\n\n{plan.natural_language_summary}", unmatched)
