"""The plan with RAG results: filter lines and the augmented question (augment_with_rag)."""
from __future__ import annotations

import logging
import re
from typing import Collection, Dict, List, Optional, Sequence
from join_registry import (
    build_join_context_block as _build_join_context_block,
    check_contradictions as _check_contradictions,
)
from text_terms import (
    MODE_ALL as _MODE_ALL,
    MODE_ALSO as _MODE_ALSO,
    MODE_LOOSE as _MODE_LOOSE,
    format_text_match as _format_text_match,  # noqa: F401  (tests reach it here)
)
from cohort_count import placeholder as _participants_placeholder
import text_formula as _text_formula
from criteria import species_condition as _species_condition
from text_evidence import study_designs as _study_designs
from criteria import normalise_age_groups as _normalise_age_groups, age_condition as _age_condition, \
    age_group_label as _age_group_label

from . import service_layer_imports as _services
from .fields import ALL_FIELDS, DIAGNOSES, OWN_LINE_RAG_FIELDS, SCANS, SEARCH_FIELDS
from .fields.scans import SCAN_FIELD_NAMES as _SCAN_FIELD_NAMES
from .fields.base import term_key as _term_key
from .cohorts import counted_cohort, counts_person_criteria, sex_of
from .plan import AugmentedQueryPlan, CheckedPlan, ParticipantAttribute, PlanAnswer, RAGField, ResolvedTerms, ResolvedTopic, ScoredFilter
from .rag import _HEALTHY_WORDS, _build_scored_filters, is_healthy_term, _participant_conditions
from .sql_writer import SqlWriter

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
    plan             : output of check_plan()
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

    unmatched_text: List[str] = []
    aug = AugmentedQueryPlan(
        plan=plan,
        resolved=resolved,
        scored_filters=scored_filters,
        topics=topics,
        augmented_question=_build_augmented_question(
            plan, resolved, unresolved_terms or {}, db_miss_terms or {},
            available_columns, topics, unmatched_text,
        ),
        unmatched_text=unmatched_text,
    )
    return aug


_BYTES_PER_GB = 1024 ** 3


def _publish_condition(plan: PlanAnswer, sql: SqlWriter) -> Optional[str]:
    """SQL condition on d.publish_date for the plan's publication dates; None
    without one, or when the database does not fill the column."""
    if not sql.has("publish_date"):
        return None
    return _services.sources().dataset_columns.published_text(
        within_months=plan.published_within_months, from_year=plan.published_from_year,
        to_year=plan.published_to_year)


def _size_conditions(plan: PlanAnswer, sql: SqlWriter) -> List[str]:
    """SQL conditions on d.size_bytes for the size limits in the plan; none
    when the database does not fill the column."""
    if not sql.has("size_bytes"):
        return []
    column = sql.column("size_bytes")
    conds: List[str] = []
    if plan.max_size_gb is not None and plan.max_size_gb > 0:
        conds.append(sql.compare(column, "<=", int(plan.max_size_gb * _BYTES_PER_GB)))
    if plan.min_size_gb is not None and plan.min_size_gb > 0:
        conds.append(sql.compare(column, ">=", int(plan.min_size_gb * _BYTES_PER_GB)))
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


def _study_structure_condition(plan: PlanAnswer, sql: SqlWriter) -> Optional[str]:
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


def _label_names(sql: SqlWriter, words: Sequence[str]) -> Optional[str]:
    """The uploader's design label contains one of *words*."""
    label = sql.or_empty(sql.column("study_longitudinal"))
    return sql.any_of(sql.contains(label, word) for word in words)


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


def _build_augmented_question(
    plan: CheckedPlan,
    resolved: List[ResolvedTerms],
    unresolved_terms: Optional[Dict[str, List[str]]] = None,
    db_miss_terms: Optional[Dict[str, List[str]]] = None,
    available_columns: Collection[str] = (),
    topics: Sequence[ResolvedTopic] = (),
    unmatched_text: Optional[List[str]] = None,
) -> str:
    """
    Inject resolved canonical codes into the natural-language summary.

    *unmatched_text*, when given, receives the description phrases left out
    because too few datasets say them (AugmentedQueryPlan.unmatched_text).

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
    sql = SqlWriter(available_columns)
    name_cond = sql.contains(sql.column("name"), plan.name_search)
    size_conds = _size_conditions(plan, sql)
    publish_cond = _publish_condition(plan, sql)
    participant_lines = _participant_conditions(plan)
    design_cond = _study_structure_condition(plan, sql)
    species_cond = _species_condition(plan.species, sql.has("species"))
    counted_sex = any(sex_of(g) for g in plan.groups if counts_person_criteria(g))
    if not plan.species and (counted_sex or any(line.lstrip().startswith("participant sex")
                                                for line in participant_lines)):
        # Participants of a sex are people unless the plan names a species:
        # "only female participants" returned female mice, rats, sheep and
        # macaques (gold request qx09: 5 of 41 results).
        species_cond = _species_condition(["human"], sql.has("species"))
    # An age group the planner left in description_search ("children") is the
    # age filter too, not the word "children" in the text.
    description_age_groups = _age_groups_only(plan.description_search)
    age_codes = _normalise_age_groups(list(plan.age_groups) + (description_age_groups or []))
    age_cond = _age_condition(age_codes, sql.has("species"))
    if age_cond:
        # The age-group line is the complete age condition (backend/vocabulary/criteria.py).
        participant_lines = [line for line in participant_lines
                             if not line.lstrip().startswith("participant age:")]
    # Unresolved terms count too: their text filter is the only thing that
    # keeps a question like "eye tracking datasets" from returning everything.
    if (not resolved and not plan.description_search and not name_cond
            and not size_conds and not publish_cond and not participant_lines
            and not any(counts_person_criteria(g) for g in plan.groups)
            and not design_cond and not species_cond and not age_cond
            and not plan.excluded_groups()
            and not any(f.has_terms(plan) for f in ALL_FIELDS)
            and not unresolved_terms and not db_miss_terms
            and not any(t.condition for t in topics)):
        return plan.natural_language_summary

    non_scan_lines: List[str] = []
    context_lines: List[str] = []

    excluded_diagnoses = DIAGNOSES.excluded_keys(plan)

    label_map = {
        RAGField.DIAGNOSIS: "diagnosis codes",
        RAGField.AUTHOR:    "author names (exact DB strings)",
        RAGField.FUNDING:   "funding sources (exact DB strings)",
    }

    for r in resolved:
        if r.field.value in _SCAN_FIELD_NAMES:
            continue  # written by SCANS (fields/scans.py)
        elif r.field == DIAGNOSES.rag_field:
            # Excluded diagnoses have lines of their own, further down.
            context_lines.extend(DIAGNOSES.asked_lines(plan, [r], [], sql))
        elif r.field in OWN_LINE_RAG_FIELDS:
            continue  # written by its search field (fields/)
        else:
            if r.all_codes:
                label = label_map.get(r.field, r.field.value)
                non_scan_lines.append(f"  {label}: {', '.join(r.all_codes)}")

    # Scans (fields/scans.py): their lines, and every field's unresolved
    # terms that are left for the VOCABULARY MISS block.
    scan_lines = SCANS.lines(plan, resolved, unresolved_terms or {}, sql, _OWN_LINE_FIELD_NAMES)
    unresolved_terms = scan_lines.unresolved

    def with_alternatives(term: str, text: Optional[str]) -> Optional[str]:
        return SCANS.with_alternatives(plan, term, text, sql)

    # Contradiction detection: build flat {field_name: [codes]} from all resolved data.
    _flat: Dict[str, List[str]] = {}
    for _term_field_codes in SCANS.asked_codes(plan, resolved).values():
        for _rag_field, _codes in _term_field_codes.items():
            _flat.setdefault(_rag_field.value, []).extend(_codes)
    for _r in resolved:
        if _r.field == RAGField.DIAGNOSIS:
            _asked_codes = [c for t, cs in _r.term_to_codes.items()
                            if _term_key(t) not in excluded_diagnoses for c in cs]
            if _asked_codes:
                _flat.setdefault(_r.field.value, []).extend(_asked_codes)

    _contradictions = _check_contradictions(_flat)
    if _contradictions:
        _hard = [w.message for w in _contradictions if w.severity == "hard"]
        _soft = [w.message for w in _contradictions if w.severity == "soft"]
        _parts: List[str] = []
        if _hard:
            _parts.append("HARD CONTRADICTION — " + " | ".join(_hard))
        if _soft:
            _parts.append("WARNING — " + " | ".join(_soft))
        context_lines.append("[Query note: " + " ".join(_parts) + "]")

    context_lines.extend(scan_lines.asked)
    context_lines.extend(scan_lines.excluded)

    # Topics: the qualified subject as one condition (see _topic_condition).
    for topic in topics:
        if topic.condition:
            label = (topic.topic.phrase or topic.topic.typed).replace('"', "").replace("'", "")
            context_lines.append(f'  topic "{label}": {topic.condition}')

    context_lines.extend(non_scan_lines)

    # Institutions, locations (fields/): a filter on the stored names, or a
    # text search where none is stored. Their unresolved terms are handled
    # there, not in the VOCABULARY MISS block below.
    unresolved_terms = dict(unresolved_terms or {})
    for search_field in SEARCH_FIELDS:
        missed = (unresolved_terms.pop(search_field.rag_field.value, [])
                  if search_field.rag_field is not None else [])
        context_lines.extend(search_field.lines(plan, resolved, missed, sql))
    # Excluded diagnoses the vocabulary does not know are excluded by their
    # words, not searched for by the VOCABULARY MISS block below.
    _unknown_diagnoses = unresolved_terms.pop(RAGField.DIAGNOSIS.value, [])
    context_lines.extend(DIAGNOSES.excluded_lines(plan, resolved, _unknown_diagnoses, sql))
    context_lines.extend(_excluded_group_lines(plan))
    _unknown_diagnoses = DIAGNOSES.unresolved_left(plan, _unknown_diagnoses)
    if _unknown_diagnoses:
        unresolved_terms[RAGField.DIAGNOSIS.value] = _unknown_diagnoses

    # Inject free-text hints for qualitative/adjectival terms that the
    # preprocessing LLM routed to description_search / name_search because they
    # can't be resolved to a DB code (e.g. "complex", "pediatric", "demanding").
    # description_search covers name, description, study fields and README.
    description_search = plan.description_search or ""
    if design_cond and _names_only_a_design(description_search):
        description_search = ""  # already the study-design filter, which also reads the label
    if _SPECIES_ONLY_RE.fullmatch(description_search):
        # The SQL stage filters d.species (with a title fallback); a README
        # match on top dropped mouse datasets whose README says "C57BL/6".
        description_search = ""
    if description_age_groups:
        description_search = ""  # the age-group line below (backend/vocabulary/criteria.py)
    # description_search is a small formula ("drawings or art", "memory but
    # not sleep"; backend/vocabulary/text_formula.py): its phrases are cleaned one by one and
    # the operators survive, instead of "or" and "not" being dropped as words.
    formula = _text_formula.parse_formula(_without_phrases(description_search, plan.request_wishes))
    not_searched = [w for w in plan.request_wishes if w.strip()]
    # Who the participants are is decided by the participant lines, never by
    # a text search for "healthy", "adult" or "male".
    said_healthy = any(is_healthy_term(t) for g in plan.groups for t in g.terms(ParticipantAttribute.DIAGNOSIS))

    def searched_words(phrase: str) -> str:
        nonlocal said_healthy
        kept_words = []
        for word in _content_words(phrase).split():
            bare = word.lower().strip(".,;:()'\"")
            if bare in _HEALTHY_WORDS and bare not in ("typical", "developing", "control"):
                said_healthy = True
            elif not (participant_lines and bare in ("adult", "adults", "male", "female", "males", "females", "men", "women")):
                kept_words.append(word)
        return " ".join(kept_words)

    formula = _text_formula.map_phrases(formula, searched_words)
    if said_healthy:
        not_searched.append("healthy (most datasets include healthy participants and few record it)")
    context_lines.extend(participant_lines)
    # The words dataset authors use for the same thing ("post-mortem" for
    # "dead people"), already checked against the catalogue
    # (check_description_alternatives). With them the user's own words stay a
    # filter even when no dataset text says them. They stand for the whole
    # search, so they are used only when it is one text search: a phrase or
    # phrases joined by OR, not "memory AND NOT sleep".
    single_search = formula is not None and _text_formula.placeholder(formula) is not None
    other_words = (sql.text(plan.description_alternatives, _MODE_ALSO)
                   if single_search else None)
    # Other conditions of the question; "[...]" lines are notes, not filters.
    filters_besides_text = bool(
        any(line.startswith("  ") for line in context_lines)
        or name_cond or size_conds or publish_cond or design_cond or species_cond or age_cond
        or unresolved_terms
        or any(g.min_subjects is not None for g in plan.groups)
    )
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
                not_searched.append(_text_formula.render(part))
                if unmatched_text is not None:
                    unmatched_text.append(_text_formula.render(part))
                continue
            kept_parts.append(part)
        formula = _text_formula.And(tuple(kept_parts)) if len(kept_parts) > 1 else (
            kept_parts[0] if kept_parts else None)
    description_match = _text_formula.compile_formula(formula)
    if description_match:
        description_match = sql.widen(description_match, other_words)
        context_lines.append(f"  dataset text: {description_match}")
    if not_searched:
        context_lines.append(
            "  not searchable (add NO condition for these): " + "; ".join(dict.fromkeys(not_searched))
        )
    if name_cond:
        context_lines.append(f"  dataset name: {name_cond}")

    # Dataset size limit — a plain condition on bids_datasets, no EXISTS needed.
    if size_conds:
        context_lines.append("  dataset size: " + " AND ".join(size_conds))

    if publish_cond:
        context_lines.append(f"  publish date: {publish_cond}")

    if design_cond:
        context_lines.append(f"  study design: {design_cond}")

    if species_cond:
        context_lines.append(f"  species (complete, no other species condition): {species_cond}")

    if age_cond:
        context_lines.append(f"  age group {_age_group_label(age_codes)} "
                             f"(complete, no other age condition): {age_cond}")

    # "At least N participants who are X": count the participants who meet
    # every criterion of the group at once (backend/vocabulary/cohort_count.py,
    # cohorts.py), one line per group. The backend expands the placeholder; a
    # dataset that does not record enough to count them goes to the uncertain
    # tier instead of counting all its subjects.
    diagnosis_codes = {
        _term_key(term): codes
        for r in resolved if r.field == RAGField.DIAGNOSIS
        for term, codes in r.term_to_codes.items()
    }
    counted_groups = set()
    for index, group in enumerate(plan.groups):
        codes = [code for term in group.terms(ParticipantAttribute.DIAGNOSIS)
                 if not is_healthy_term(term)
                 for code in diagnosis_codes.get(_term_key(term), [])]
        cohort = counted_cohort(group, codes)
        count = _participants_placeholder(cohort) if cohort else None
        if count:
            counted_groups.add(index)
            context_lines.append(
                f"  participants (at least {group.min_subjects} participants who meet all criteria of "
                f"the group; complete, add no other count of participants or subjects): {count}"
            )

    # A minimum without a diagnosis is the size of the dataset: a HAVING hint
    # on the total subject count ("datasets with at least 50 participants").
    min_subjects_values = [
        g.min_subjects for i, g in enumerate(plan.groups)
        if g.min_subjects is not None and i not in counted_groups
    ]
    if min_subjects_values:
        n = max(min_subjects_values)
        context_lines.append(
            f"  subject count: HAVING COUNT(DISTINCT o.subject) >= {n}"
            " [apply this HAVING clause on the outer query, not in a subquery]"
        )

    # Warn about terms that RAG could not map — prevent SQL model from generating
    # broken text filters on canonical-code columns (diagnosis, task, datatype, suffix).
    if unresolved_terms:
        missing_parts = []
        for field_name, terms in unresolved_terms.items():
            missing_parts.append(f"{field_name}: {', '.join(repr(t) for t in terms)}")
        # One 'loose' text_match() per term: the dataset must contain the
        # term's most distinctive word anywhere in its text (README included);
        # the other words only move it up in the ranking.
        text_suggestions = []
        for terms in unresolved_terms.values():
            for term in terms:
                suggestion = with_alternatives(term, sql.text([term], _MODE_LOOSE))
                if suggestion and suggestion not in text_suggestions:
                    text_suggestions.append(suggestion)
        ilike_hint = ""
        if text_suggestions:
            ilike_hint = (
                " For free-text search use: "
                + " AND ".join(text_suggestions)
            )
        context_lines.append(
            "[VOCABULARY MISS — these terms are not in the known concept vocabulary: "
            + "; ".join(missing_parts)
            + ". Do NOT filter bids_participants.diagnosis or bids_objects.task/datatype/suffix "
            "for these terms — those columns store canonical codes, not free text."
            + ilike_hint + "]"
        )

    # Warn about codes that resolved in the vocabulary but have zero DB rows.
    # The SQL model must omit these from EXISTS filters (they always return empty).
    if db_miss_terms:
        miss_parts = []
        for field_name, codes in db_miss_terms.items():
            unique_codes = list(dict.fromkeys(codes))  # deduplicate
            miss_parts.append(
                f"{field_name}: {', '.join(repr(c) for c in unique_codes)}"
            )
        context_lines.append(
            "[DB MISS — resolved codes with zero rows in the database: "
            + "; ".join(miss_parts)
            + ". These terms resolve in the vocabulary but have no patient/scan data yet. "
            "Omit these codes from EXISTS filters entirely — do not include them in "
            "IN (...) lists or = comparisons. If a broader parent code is available "
            "(e.g. 'anxiety_disorder' when children like 'panic_disorder' are missing), "
            "use the parent code instead.]"
        )

    if not context_lines:
        return plan.natural_language_summary

    header = (
        "[Resolved DB filters — copy each filter expression verbatim into the SQL WHERE clause]"
    )
    join_block = _build_join_context_block()
    context = join_block + "\n\n" + header + "\n" + "\n".join(context_lines)
    return f"{context}\n\n{plan.natural_language_summary}"
