"""The plan with RAG results: filter lines and the augmented question (augment_with_rag)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Collection, Dict, List, NamedTuple, Optional, Sequence, Tuple
from vocabulary.conditions.join_registry import check_contradictions as _check_contradictions
from vocabulary.text_search.text_terms import (
    MODE_ALL as _MODE_ALL,
    MODE_ALSO as _MODE_ALSO,
    MODE_LOOSE as _MODE_LOOSE,
    format_text_match as _format_text_match,  # noqa: F401  (tests reach it here)
)
from vocabulary.conditions.cohort_count import placeholder as _participants_placeholder
from vocabulary.text_search import text_formula as _text_formula
from sqlglot import exp
from vocabulary.conditions.criteria import species_condition as _species_condition, species_words as _species_words
from vocabulary.words.describing_words import words as _describing_words
from vocabulary.words.request_words import words as _request_words
from vocabulary.concepts.text_evidence import study_designs as _study_designs
from vocabulary.conditions.criteria import normalise_age_groups as _normalise_age_groups, age_condition as _age_condition, \
    age_group_label as _age_group_label
from ..plan import CatalogueField

from .. import service_layer_imports as _services
from .fields import ALL_FIELDS, DIAGNOSES, OWN_LINE_RAG_FIELDS, SCANS, SEARCH_FIELDS
from .fields.scans import SCAN_FIELD_NAMES as _SCAN_FIELD_NAMES
from .fields.base import term_key as _term_key
from .cohorts import counted_cohort, counts_person_criteria, sex_of
from ..filters import (all_of, ContradictionNote, DbMissNote, Entry, FilterKind, FilterLine, Filters, MissedTerm,
                      VocabularyMissNote)
from ..plan import AugmentedQueryPlan, CheckedPlan, ParticipantAttribute, CodesByField, PlanAnswer, RagResults, ResolvedTopic, ScoredFilter
from .rag import _build_scored_filters, is_healthy_term, _participant_conditions
from .sql_writer import Condition, SqlWriter

log = logging.getLogger("preprocess")

_OWN_LINE_FIELD_NAMES = frozenset(f.value for f in OWN_LINE_RAG_FIELDS)


def augment_with_rag(
    plan: CheckedPlan,
    rag: Optional[RagResults] = None,
    available_columns: Collection[str] = (),
    topics: Optional[List[ResolvedTopic]] = None,
) -> AugmentedQueryPlan:
    """
    Combine a CheckedPlan with RAG results to produce an AugmentedQueryPlan,
    ready for the SQL generation LLM.

    *rag* (RagResults; none without a retriever):
      codes      e.g. {"diagnosis": {"schizophrenia": ["schizophrenia_spectrum"]},
                       "datatype": {"fMRI": ["func"]}, "suffix": {"fMRI": ["bold"]}}
      unresolved terms no code was found for: a warning in the augmented
                 question, so the SQL model does not fall back to text
                 searches on canonical-code columns.
      db_misses  codes the vocabulary has but no dataset: a DB_MISS warning,
                 so the SQL model omits those filters rather than writing an
                 always-false EXISTS.
    """
    rag = rag or RagResults()
    resolved = rag.codes

    topics = list(topics or [])
    # An excluded scan must not move datasets up.
    excluded_scans = SCANS.excluded_keys(plan)
    scored_filters = _build_scored_filters(
        {field: {term: codes for term, codes in term_map.items()
                 if field not in _SCAN_FIELD_NAMES or _term_key(term) not in excluded_scans}
         for field, term_map in rag.codes.items()},
        rag.scores)
    seen = {(f.field, f.code) for f in scored_filters}
    for topic in topics:
        for code in topic.codes:
            if (CatalogueField.TASK, code) not in seen:
                seen.add((CatalogueField.TASK, code))
                scored_filters.append(
                    ScoredFilter(field=CatalogueField.TASK, code=code, score=topic.scores.get(code, 1.0)))

    question = _build_augmented_question(
        plan, resolved, rag.unresolved, rag.db_misses, available_columns, topics)
    return AugmentedQueryPlan(
        plan=plan,
        resolved=resolved,
        scored_filters=scored_filters,
        topics=topics,
        filters=question.filters,
        unmatched_text=question.unmatched_text,
    )


_BYTES_PER_GB = 1024 ** 3


def _publish_condition(plan: PlanAnswer, sql: SqlWriter) -> Condition:
    """The condition on d.publish_date for the plan's publication dates; None
    without one, or when the database does not fill the column."""
    if not sql.has("publish_date"):
        return None
    return _services.sources().dataset_columns.published(
        within_months=plan.published_within_months, from_year=plan.published_from_year,
        to_year=plan.published_to_year, alias=sql.dataset)


def _size_conditions(plan: PlanAnswer, sql: SqlWriter) -> List[exp.Expr]:
    """The conditions on d.size_bytes for the size limits in the plan; none
    when the database does not fill the column."""
    if not sql.has("size_bytes"):
        return []
    column = sql.column("size_bytes")
    conds: List[exp.Expr] = []
    if plan.max_size_gb is not None and plan.max_size_gb > 0:
        conds.append(sql.compare(column, "<=", int(plan.max_size_gb * _BYTES_PER_GB)))
    if plan.min_size_gb is not None and plan.min_size_gb > 0:
        conds.append(sql.compare(column, ">=", int(plan.min_size_gb * _BYTES_PER_GB)))
    return conds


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
        tsquery = _services.tsquery()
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
        tsquery = _services.tsquery()
    except ImportError:
        return False
    counts = tsquery.count_matches(alternatives, _MODE_ALL)
    if not counts or any(c is None for c in counts):
        return False
    return sum(counts) < _MIN_TEXT_MATCHES


def _content_words(text: str) -> str:
    """*text* without the words that describe the request (backend/vocabulary/lists/request_words.yaml).

    An ambiguous request word stays when a neighbour is content:
    "deep brain stimulation" keeps "deep", "open data, classification" is "".
    """
    listed = _request_words()
    if listed.wish_phrases is not None:
        text = listed.wish_phrases.sub(" ", text)
    words = text.split()
    bare = [w.lower().strip(".,;:()'\"") for w in words]

    def content(i: int) -> bool:
        return (0 <= i < len(bare) and bare[i] not in listed.request
                and bare[i] not in listed.ambiguous and bare[i] not in listed.joining)

    kept = [
        word for i, word in enumerate(words)
        if bare[i] not in listed.request
        and (bare[i] not in listed.ambiguous or content(i - 1) or content(i + 1))
    ]
    return " ".join(kept)


def _age_groups_only(description_search: Optional[str]) -> Optional[List[str]]:
    """The age groups, when *description_search* names nothing else ("pediatric", "kids")."""
    text = (description_search or "").lower().replace("_", " ")
    words = [w for w in re.findall(r"[a-z]+(?:-[a-z]+)*", text) if w not in _request_words().around_age_group]
    if not words:
        return None
    # The whole phrase ("older adults"), or every word on its own ("kids, teenagers").
    whole = _normalise_age_groups([" ".join(words)])
    if whole:
        return whole
    if all(_normalise_age_groups([w]) for w in words):
        return _normalise_age_groups(words)
    return None


def _names_only_species(text: str) -> bool:
    """True for a text made only of species words and the words around them ("data from rats")."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not words:
        return False
    species = _species_words()
    longest = max((len(p.split()) for p in species), default=1)
    around = _request_words().around_species
    i = 0
    while i < len(words):
        n = next((n for n in range(min(longest, len(words) - i), 0, -1)
                  if " ".join(words[i:i + n]) in species), 0)
        if not n and words[i] not in around:
            return False
        i += n or 1
    return True


def _study_structure_condition(plan: PlanAnswer, sql: SqlWriter) -> Condition:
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
    text = sql.text(list(design.text_words))
    if not sql.has("study_longitudinal"):
        return text
    own = _label_names(sql, design.label_words)
    others = [word for name, other in designs.items() if name != plan.study_structure
              for word in other.label_words]
    named = sql.any_of([own, text])
    if not others:
        return named
    return sql.all_of([sql.not_all_of([_label_names(sql, others), sql.negate(own)]), named])


def _label_names(sql: SqlWriter, words: Sequence[str]) -> Condition:
    """The uploader's design label contains one of *words*."""
    label = sql.or_empty(sql.column("study_longitudinal"))
    return sql.any_of(sql.contains(label, word) for word in words)


def _names_only_a_design(text: str) -> bool:
    """*text* only names a study design (text_evidence.study_designs request_words)."""
    def norm(words: str) -> str:
        return " ".join(words.lower().replace("-", " ").split())
    return norm(text) in {norm(word) for design in _study_designs().values() for word in design.request_words}


def _excluded_group_lines(plan: PlanAnswer) -> List[FilterLine]:
    """One line per group with quantifier none that is more than a diagnosis
    ("no left-handed participants", "no epilepsy patients over 60").

    No fixed SQL exists for these yet: the line describes the participants in
    words for the SQL model, and the compiler declines it (its label is no
    complete condition).
    """
    lines: List[FilterLine] = []
    for group in plan.other_excluded_groups:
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
            lines.append(FilterLine(kind=FilterKind.NO_PARTICIPANT, words=parts))
    return lines


class AugmentedQuestion(NamedTuple):
    """What _build_augmented_question builds."""
    filters: Filters
    # The description phrases left out because too few datasets say them
    # (AugmentedQueryPlan.unmatched_text).
    unmatched_text: List[str]
    summary: str

    @property
    def text(self) -> str:
        """What the SQL model receives (AugmentedQueryPlan.augmented_question)."""
        return self.filters.render(self.summary)


@dataclass(frozen=True)
class _DatasetConditions:
    """The conditions on the dataset row and on who the participants are."""
    name: Condition
    size: List[exp.Expr]
    publish: Condition
    design: Condition
    species: Condition
    age: Condition
    age_codes: List[str]
    # Age groups the planner left in description_search ("children").
    description_age_groups: Optional[List[str]]
    participant_lines: List[FilterLine]


def _dataset_conditions(plan: PlanAnswer, sql: SqlWriter) -> _DatasetConditions:
    """The dataset and participant conditions of *plan*; a column the
    database does not fill gets no condition."""
    participant_lines = _participant_conditions(plan)
    species = _species_condition(plan.species, sql.has("species"))
    counted_sex = any(sex_of(g) for g in plan.groups if counts_person_criteria(g))
    if not plan.species and (counted_sex or any(
            line.kind in (FilterKind.PARTICIPANT_SEX, FilterKind.PARTICIPANT_SEX_AND_AGE)
            for line in participant_lines)):
        # Participants of a sex are people unless the plan names a species:
        # "only female participants" returned female mice, rats, sheep and
        # macaques (gold request qx09: 5 of 41 results).
        species = _species_condition(["human"], sql.has("species"))
    # An age group the planner left in description_search ("children") is the
    # age filter too, not the word "children" in the text.
    description_age_groups = _age_groups_only(plan.description_search)
    age_codes = _normalise_age_groups(list(plan.age_groups) + (description_age_groups or []))
    age = _age_condition(age_codes, sql.has("species"))
    if age:
        # The age-group line is the complete age condition (backend/vocabulary/conditions/criteria.py).
        participant_lines = [line for line in participant_lines if line.kind is not FilterKind.PARTICIPANT_AGE]
    return _DatasetConditions(
        name=sql.contains(sql.column("name"), plan.name_search),
        size=_size_conditions(plan, sql),
        publish=_publish_condition(plan, sql),
        design=_study_structure_condition(plan, sql),
        species=species,
        age=age,
        age_codes=age_codes,
        description_age_groups=description_age_groups,
        participant_lines=participant_lines,
    )


def _dataset_lines(conditions: _DatasetConditions) -> List[FilterLine]:
    """The lines of the conditions on the dataset row."""
    lines = []
    if conditions.name:
        lines.append(FilterLine(kind=FilterKind.DATASET_NAME, condition=conditions.name))
    # Dataset size limit — a plain condition on bids_datasets, no EXISTS needed.
    if conditions.size:
        lines.append(FilterLine(kind=FilterKind.DATASET_SIZE, condition=all_of(*conditions.size)))
    if conditions.publish:
        lines.append(FilterLine(kind=FilterKind.PUBLISH_DATE, condition=conditions.publish))
    if conditions.design:
        lines.append(FilterLine(kind=FilterKind.STUDY_DESIGN, condition=conditions.design))
    if conditions.species:
        lines.append(FilterLine(kind=FilterKind.SPECIES, condition=conditions.species))
    if conditions.age:
        lines.append(FilterLine(kind=FilterKind.AGE_GROUP, terms=[_age_group_label(conditions.age_codes)],
                                condition=conditions.age))
    return lines


def _asked_diagnosis_lines(plan: PlanAnswer, resolved: CodesByField, sql: SqlWriter) -> List[FilterLine]:
    """The asked diagnoses; excluded ones have lines of their own (_search_field_lines)."""
    return DIAGNOSES.asked_lines(plan, resolved, [], sql)


_NAME_KINDS = {CatalogueField.AUTHOR: FilterKind.AUTHORS, CatalogueField.FUNDING: FilterKind.FUNDING}


def _code_lines(resolved: CodesByField) -> List[FilterLine]:
    """The exact names of the fields no search field writes (author, funding)."""
    lines = []
    for field, term_to_codes in resolved.items():
        all_codes = list(dict.fromkeys(c for codes in term_to_codes.values() for c in codes))
        if field in _NAME_KINDS and all_codes:
            lines.append(FilterLine(kind=_NAME_KINDS[field], terms=list(term_to_codes), words=all_codes))
    return lines


def _contradiction_lines(plan: PlanAnswer, resolved: CodesByField) -> List[ContradictionNote]:
    """A note on asked scan and diagnosis codes that cannot occur together."""
    codes_by_field: Dict[str, List[str]] = {}
    for field_codes in SCANS.asked_codes(plan, resolved).values():
        for field, codes in field_codes.items():
            codes_by_field.setdefault(field.value, []).extend(codes)
    excluded_diagnoses = DIAGNOSES.excluded_keys(plan)
    asked = [code for term, codes in resolved.get(CatalogueField.DIAGNOSIS, {}).items()
             if _term_key(term) not in excluded_diagnoses for code in codes]
    if asked:
        codes_by_field.setdefault(CatalogueField.DIAGNOSIS.value, []).extend(asked)
    contradictions = _check_contradictions(codes_by_field)
    if not contradictions:
        return []
    return [ContradictionNote(hard=[w.message for w in contradictions if w.severity == "hard"],
                              soft=[w.message for w in contradictions if w.severity == "soft"])]


def _topic_lines(topics: Sequence[ResolvedTopic]) -> List[FilterLine]:
    """Topics: the qualified subject as one condition (see _topic_condition)."""
    return [FilterLine(kind=FilterKind.TOPIC, terms=[topic.topic.phrase or topic.topic.typed],
                       condition=topic.condition)
            for topic in topics if topic.condition]


def _search_field_lines(plan: PlanAnswer, resolved: CodesByField,
                        unresolved: Dict[str, List[str]],
                        sql: SqlWriter) -> Tuple[List[FilterLine], Dict[str, List[str]]]:
    """The lines of institutions, locations (fields/) and excluded diagnoses,
    and the unresolved terms left for the VOCABULARY MISS note.

    Institutions and locations are a filter on the stored names, or a text
    search where none is stored: their unresolved terms are handled there.
    Excluded diagnoses the vocabulary does not know are excluded by their
    words, not searched for.
    """
    lines: List[FilterLine] = []
    handled = set()
    for search_field in SEARCH_FIELDS:
        field = search_field.rag_field
        missed = unresolved.get(field.value, []) if field is not None and field.value not in handled else []
        if field is not None:
            handled.add(field.value)
        lines.extend(search_field.lines(plan, resolved, missed, sql))
    unknown_diagnoses = unresolved.get(CatalogueField.DIAGNOSIS.value, [])
    lines.extend(DIAGNOSES.excluded_lines(plan, resolved, unknown_diagnoses, sql))
    left = {field: terms for field, terms in unresolved.items()
            if field not in handled and field != CatalogueField.DIAGNOSIS.value}
    still_unknown = DIAGNOSES.unresolved_left(plan, unknown_diagnoses)
    if still_unknown:
        left[CatalogueField.DIAGNOSIS.value] = still_unknown
    return lines, left


def _bare_words(phrase: str) -> List[Tuple[str, str]]:
    """(word, its lower-case form without punctuation) for each content word."""
    return [(word, word.lower().strip(".,;:()'\"")) for word in _content_words(phrase).split()]


def _healthy_word(bare: str) -> bool:
    """A word that only says healthy (backend/vocabulary/lists/describing_words.yaml)."""
    listed = _describing_words()
    return bare in listed.healthy and bare not in listed.healthy_kept_in_text


def _says_healthy(phrase: str) -> bool:
    return any(_healthy_word(bare) for _, bare in _bare_words(phrase))


def _searched_words(phrase: str, has_participant_lines: bool) -> str:
    """*phrase* without the words the participant lines decide."""
    return " ".join(word for word, bare in _bare_words(phrase)
                    if not _healthy_word(bare)
                    and not (has_participant_lines and bare in _describing_words().participant_line_words))


def _description_lines(plan: PlanAnswer, conditions: _DatasetConditions, sql: SqlWriter,
                       filters_besides_text: bool) -> Tuple[List[FilterLine], List[str]]:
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
    if _names_only_species(description_search):
        # The SQL stage filters d.species (with a title fallback); a README
        # match on top dropped mouse datasets whose README says "C57BL/6".
        description_search = ""
    if conditions.description_age_groups:
        description_search = ""  # the age-group line (backend/vocabulary/conditions/criteria.py)
    # description_search is a small formula ("drawings or art", "memory but
    # not sleep"; backend/vocabulary/text_search/text_formula.py): its phrases are cleaned one by one and
    # the operators survive, instead of "or" and "not" being dropped as words.
    formula = _text_formula.parse_formula(_without_phrases(description_search, plan.request_wishes))
    not_searched = [w for w in plan.request_wishes if w.strip()]
    # Who the participants are is decided by the participant lines, never by
    # a text search for "healthy", "adult" or "male".
    said_healthy = (any(is_healthy_term(t) for g in plan.groups
                                       for t in g.terms(ParticipantAttribute.DIAGNOSIS))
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
    other_words = (sql.text(plan.description_alternatives, _MODE_ALSO)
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
        lines.append(FilterLine(kind=FilterKind.DATASET_TEXT, condition=sql.widen(description_match, other_words)))
    if not_searched:
        lines.append(FilterLine(kind=FilterKind.NOT_SEARCHABLE, terms=not_searched))
    return lines, unmatched


def _count_lines(plan: PlanAnswer, resolved: CodesByField) -> List[FilterLine]:
    """One line per group with a minimum number of participants.

    "At least N participants who are X": count the participants who meet
    every criterion of the group at once (backend/vocabulary/conditions/cohort_count.py,
    cohorts.py). The backend expands the placeholder; a dataset that does not
    record enough to count them goes to the uncertain tier instead of
    counting all its subjects. A minimum without anyone named is the size of
    the dataset: a HAVING hint on the total subject count ("datasets with at
    least 50 participants").
    """
    diagnosis_codes = {
        _term_key(term): codes
        for term, codes in resolved.get(CatalogueField.DIAGNOSIS, {}).items()
    }
    lines = []
    uncounted_minimums = []
    for group in plan.groups:
        codes = [code for term in group.terms(ParticipantAttribute.DIAGNOSIS)
                 if not is_healthy_term(term)
                 for code in diagnosis_codes.get(_term_key(term), [])]
        cohort = counted_cohort(group, codes)
        count = _participants_placeholder(cohort) if cohort else None
        if count:
            lines.append(FilterLine(kind=FilterKind.PARTICIPANT_COUNT, minimum=group.min_subjects,
                                    terms=group.terms(ParticipantAttribute.DIAGNOSIS), condition=count))
        elif group.min_subjects is not None:
            uncounted_minimums.append(group.min_subjects)
    if uncounted_minimums:
        subjects = exp.Count(this=exp.Distinct(expressions=[exp.column("subject", table="o")]))
        lines.append(FilterLine(kind=FilterKind.SUBJECT_COUNT,
                                condition=exp.GTE(this=subjects, expression=exp.Literal.number(max(uncounted_minimums)))))
    return lines


def _vocabulary_miss_note(plan: PlanAnswer, unresolved: Dict[str, List[str]],
                          sql: SqlWriter) -> Optional[VocabularyMissNote]:
    """A note on the terms RAG could not map, so the SQL model writes no
    broken text filter on a canonical-code column (diagnosis, task, datatype,
    suffix). One 'loose' text_match() per term: the dataset must contain the
    term's most distinctive word anywhere in its text (README included); the
    other words only move it up in the ranking."""
    if not unresolved:
        return None
    return VocabularyMissNote(missed=[
        MissedTerm(field=field_name, term=term,
                   search=SCANS.with_alternatives(plan, term, sql.text([term], _MODE_LOOSE), sql))
        for field_name, terms in unresolved.items() for term in terms])


def _db_miss_note(db_miss_terms: Dict[CatalogueField, List[str]]) -> Optional[DbMissNote]:
    """A note on codes that resolved in the vocabulary but have zero rows in
    the database: an EXISTS filter on them always returns nothing."""
    return DbMissNote(codes={str(f): codes for f, codes in db_miss_terms.items()}) if db_miss_terms else None


def _build_augmented_question(
    plan: CheckedPlan,
    resolved: CodesByField,
    unresolved_terms: Optional[Dict[str, List[str]]] = None,
    db_miss_terms: Optional[Dict[CatalogueField, List[str]]] = None,
    available_columns: Collection[str] = (),
    topics: Sequence[ResolvedTopic] = (),
) -> AugmentedQuestion:
    """
    The filter lines and notes for the plan, with the resolved canonical codes.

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
    backend expands them into full-text predicates (backend/vocabulary/text_search/text_terms.py).

    Author and funding are listed as exact DB strings.
    """
    summary = plan.natural_language_summary
    sql = SqlWriter(available_columns)
    conditions = _dataset_conditions(plan, sql)
    # Scans (fields/scans.py) take every field's unresolved terms a list of
    # alternatives names; the search fields take their own.
    scans = SCANS.lines(plan, resolved, unresolved_terms or {}, sql, _OWN_LINE_FIELD_NAMES)
    field_lines, unresolved = _search_field_lines(plan, resolved, scans.unresolved, sql)
    before_text: List[Entry] = [
        *_asked_diagnosis_lines(plan, resolved, sql),
        *_contradiction_lines(plan, resolved),
        *scans.asked, *scans.excluded,
        *_topic_lines(topics),
        *_code_lines(resolved),
        *field_lines,
        *_excluded_group_lines(plan),
        *conditions.participant_lines,
    ]
    after_text = _dataset_lines(conditions) + _count_lines(plan, resolved)
    # Unresolved terms count too: their text filter is the only thing that
    # keeps a question like "eye tracking datasets" from returning everything.
    # The notes are no filters.
    filters_besides_text = bool(unresolved) or bool(after_text) or any(
        isinstance(entry, FilterLine) for entry in before_text)
    # A field term that writes no line ("no healthy controls") still asks something.
    if not (filters_besides_text or plan.description_search or db_miss_terms
            or any(f.has_terms(plan) for f in ALL_FIELDS)):
        return AugmentedQuestion(Filters(), [], summary)
    text_lines, unmatched = _description_lines(plan, conditions, sql, filters_besides_text)
    notes: List[Entry] = [note for note in (_vocabulary_miss_note(plan, unresolved, sql), _db_miss_note(db_miss_terms or {}))
             if note]
    return AugmentedQuestion(Filters(entries=[*before_text, *text_lines, *after_text, *notes]), unmatched, summary)


def _build_filters(
    plan: CheckedPlan,
    resolved: CodesByField,
    unresolved_terms: Optional[Dict[str, List[str]]] = None,
    db_miss_terms: Optional[Dict[CatalogueField, List[str]]] = None,
    available_columns: Collection[str] = (),
    topics: Sequence[ResolvedTopic] = (),
) -> Filters:
    """The filter lines and notes alone (_build_augmented_question)."""
    return _build_augmented_question(plan, resolved, unresolved_terms, db_miss_terms,
                                     available_columns, topics).filters
