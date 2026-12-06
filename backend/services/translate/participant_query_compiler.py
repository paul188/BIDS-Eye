"""Deterministic SQL compilation: the model reads the question, code writes the SQL.

The language model extracts the intent into a plan (preprocess.CheckedPlan), RAG resolves its
terms to codes, and preprocess/ writes most conditions as complete SQL
lines of the augmented question ("scan", "species", "participant age",
"dataset text", ...). Asking a second model to AND those lines together added
variation without adding information: the same request came back as 0, 23 or
177 datasets in three runs. This module builds the query itself:

  - diagnosis groups from the typed plan (AND or OR between groups, the
    diagnoses of a group are alternatives, "at least N patients with X");
  - every filter line that is a complete condition, ANDed (an excluded
    diagnosis or scan is one: "not diagnosis", "not scan");
  - fixed conditions for plan fields that have no line: a primary paper
    (doi_required), sessions per subject (min_sessions), a named
    preprocessing pipeline (fMRIPrep, MRIQC, ... from bids_derivatives);
  - sidecar values (metadata_filters): field strength, scanner, tracer,
    repetition time, sampling rate (_sidecar_conditions).

Anything that needs interpretation declines with a reason and goes through
the SQL model: comparisons, institutions, authors, licences, per-subject
scan requirements, contradictions. The check
is a whitelist: a plan field this module does not know must hold its default,
so a field added later never compiles by accident.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from cohort_count import Quantifier, placeholder as participants_placeholder
from text_terms import MODE_ALL, MODE_SHORT, diagnosis_alternatives, diagnosis_qualifier, format_text_match

from services.schema.tables import datasets as _datasets, objects as _objects
from sqlglot import exp

from services.sources import derivatives, file_metadata, papers, participants, query
from services.schema import sidecar_fields
from services.schema.value_types import FIELD_STRENGTH, SidecarField, SidecarKey, SidecarValue
from services.sources.comparisons import (RECORDED, Above, AtLeast, AtMost, Below, Comparison, Contains,
                                          OneOf, compare, compare_columns)


_CODE_RE = re.compile(r"^[a-z0-9_]+$")


def _is_healthy_term(term: str) -> bool:
    try:
        from preprocess import _is_healthy_term as check
    except ImportError:  # pragma: no cover - outside the backend
        return False
    return check(term)

# Plan fields the compiler reads, or that do not change the SQL.
_KNOWN_PLAN_FIELDS = frozenset({
    "natural_language_summary",
    "groups", "group_operator", "scan_requirements",
    "ordering",   # ORDER BY / LIMIT (order_clause)
    # Written by preprocess/ as complete filter lines, read from there:
    "age_groups", "description_search", "description_alternatives", "request_wishes",
    "scan_term_alternatives",
    "species", "study_structure", "max_size_gb", "min_size_gb", "topics", "name_search",
    "published_within_months", "published_from_year", "published_to_year",
    "location_terms",
    "dropped_alternatives",   # not searched
    # Built here (_fixed_conditions, _sidecar_conditions):
    "doi_required", "min_sessions", "metadata_filters",
})

# For plans that are not pydantic models (tests, dicts): the fields that must be empty.
_UNSUPPORTED_PLAN_FIELDS = (
    "author_names",
    "license_search",
    "funding_terms",
    "institution_terms",
    "excluded_institution_terms",
    "count_comparison",
)

# Participant criteria with a filter line or a condition built here: the
# diagnosis (here), sex and age (preprocess/ "participant ..." lines).
_COMPILED_ATTRIBUTES = frozenset({"diagnosis", "sex", "age"})

_FILTER_HEADER = "[Resolved DB filters"
# A plain scan line, or a list of alternatives that preprocess/ already
# joined with OR into one parenthesised condition ("scan any of ...").
_SCAN_LINE_RE = re.compile(
    r'^  scan(?: task)? "[^"]*": (?P<condition>.+)$'
    r'|^  scan any of "[^"]*"(?:, "[^"]*")+ \(alternatives, one is enough\): (?P<any_of>\(.+\))$'
)
# The age-group line (backend/vocabulary/criteria.py age_condition), copied as it is.
_AGE_LINE_RE = re.compile(
    r"^  age group [a-z ]+ \(complete, no other age condition\): (?P<condition>\(.+\))$")
# Lines the compiler builds from the typed plan itself: the diagnosis of a
# group and, with a minimum, the count of its participants.
_DIAGNOSIS_LINE_RE = re.compile(r"^  (?:diagnosis\b[^:]*|participants \([^)]*\)): ")


@dataclass(frozen=True)
class Compiled:
    """The compiled SQL, or why this plan goes to the SQL model instead."""
    sql: Optional[str]
    reason: str = ""


def _decline(reason: str) -> Compiled:
    return Compiled(sql=None, reason=reason)


# The label a filter line starts with, before the words of the request.
_LINE_LABEL_RE = re.compile(r'^  ([a-z][a-z /-]*?) ?[":(]')


def _line_kind(line: str) -> str:
    """The label of a filter line: for a log, which must not hold what people searched for."""
    match = _LINE_LABEL_RE.match(line)
    return match.group(1) if match else "unknown"


def _value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _empty(value: Any) -> bool:
    return value is None or value is False or value == "" or value == [] or value == {}


def _unsupported_field(plan: Any) -> Optional[str]:
    """The first plan field that asks for something the compiler cannot build."""
    fields = getattr(type(plan), "model_fields", None)
    if fields:
        for name, info in fields.items():
            if name in _KNOWN_PLAN_FIELDS:
                continue
            value = getattr(plan, name, None)
            default = info.get_default(call_default_factory=True)
            if value != default and not (_empty(value) and _empty(default)):
                return name
        return None
    for name in _UNSUPPORTED_PLAN_FIELDS:
        if not _empty(_value(plan, name)):
            return name
    return None


def _quantifier(group: Any) -> Quantifier:
    return Quantifier(_value(group, "quantifier", None) or Quantifier.SOME)


def _group_attributes(group: Any) -> set:
    criteria = _value(group, "criteria", None)
    if criteria is not None:
        return {getattr(a, "value", a) for a in (_value(c, "attribute") for c in criteria)}
    # A plain dict with the flat keys (tests).
    flat = {"diagnosis": "diagnosis_terms", "sex": "sex", "handedness": "handedness"}
    found = {a for a, key in flat.items() if not _empty(_value(group, key))}
    if _value(group, "age_min") is not None or _value(group, "age_max") is not None:
        found.add("age")
    return found


def _unsupported_group(group: Any) -> Optional[str]:
    """Why a participant group cannot be compiled, or None."""
    attributes = _group_attributes(group)
    for attribute in sorted(attributes - _COMPILED_ATTRIBUTES):
        return f"group criterion {attribute}"
    quantifier = _quantifier(group)
    if quantifier is Quantifier.NONE and attributes != {"diagnosis"}:
        # Only a plain excluded diagnosis has a line ("not diagnosis ...").
        return "excluded group beyond a diagnosis"
    if quantifier is Quantifier.ALL and "diagnosis" in attributes:
        # Every participant has the diagnosis: no line says so.
        return "every participant has a diagnosis"
    return None


def _resolved_diagnoses(resolved: Iterable[Any]) -> Dict[str, List[str]]:
    terms: Dict[str, List[str]] = {}
    for item in resolved or []:
        field = _value(item, "field")
        if getattr(field, "value", field) != "diagnosis":
            continue
        for term, codes in (_value(item, "term_to_codes", {}) or {}).items():
            key = str(term).strip().casefold()
            bucket = terms.setdefault(key, [])
            for code in codes or []:
                code = str(code).strip().lower()
                if code not in bucket:
                    bucket.append(code)
    return terms


def _group_condition(group: Any, resolved: Dict[str, List[str]]) -> Optional[str]:
    raw_terms = [str(term).strip() for term in (_value(group, "diagnosis_terms", []) or [])]
    if not raw_terms or any(not term for term in raw_terms):
        return None
    # "Healthy controls" is not searched and not filtered (preprocess/,
    # _is_healthy_term): most datasets include healthy people, few record it.
    raw_terms = [term for term in raw_terms if not _is_healthy_term(term)]
    if not raw_terms:
        return ""

    codes: List[str] = []
    term_map: Dict[str, List[str]] = {}
    unknown: List[str] = []
    for term in raw_terms:
        matched = resolved.get(term.casefold())
        if not matched:
            # Not in the vocabulary ("bipolar syndrome", "Covid-19"): the
            # dataset's title and description name it, or nothing does.
            if not re.fullmatch(r"[\w' -]+", term):
                return None
            unknown.append(term)
            continue
        valid = [code for code in matched if _CODE_RE.fullmatch(code)]
        if len(valid) != len(matched):
            return None
        term_map[term] = valid
        for code in valid:
            if code not in codes:
                codes.append(code)

    parts: List[str] = []
    qualifiers = {term: diagnosis_qualifier(term, codes_) for term, codes_ in term_map.items()}
    if any(qualifiers.values()):
        # A term whose codes miss one of its disease words ("Lewy body
        # dementia" → the dementia codes) needs those words in the dataset
        # text: each such term is its own alternative (text_terms.diagnosis_qualifier).
        for term, words in qualifiers.items():
            part = f"({_coded_participant(term_map[term])}"
            text = format_text_match(diagnosis_alternatives({term: term_map[term]}), MODE_SHORT)
            part += f" OR {text})" if text else ")"
            if words:
                part = f"({part} AND {format_text_match([' '.join(words)], MODE_ALL)})"
            parts.append(part)
    elif codes:
        parts.append(_coded_participant(codes))
        text = format_text_match(diagnosis_alternatives(term_map), MODE_SHORT)
        if text:
            parts.append(text)
    for term in unknown:
        unknown_text = format_text_match([term.lower()], MODE_SHORT)
        if unknown_text:  # None when nothing searchable is left
            parts.append(unknown_text)
    if not parts:
        return None
    condition = "(" + " OR ".join(parts) + ")"
    minimum = _value(group, "min_subjects")
    if minimum is None:
        return condition
    if not codes:
        return None  # a patient count needs coded diagnoses
    # "At least N patients with X (over 50)": the dataset is about X, and N of
    # its participants are known to meet all criteria (backend/vocabulary/cohort_count.py;
    # a dataset that does not record enough goes to the uncertain tier).
    count = _count(group, codes)
    if count is None:
        return None
    return f"({condition} AND {count})"


def _typed_group(group: Any) -> Any:
    """*group* as a ParticipantGroup: plans in tests are dicts with the flat keys."""
    from preprocess import ParticipantGroup
    if isinstance(group, ParticipantGroup):
        return group
    return ParticipantGroup.model_validate({"group_name": "group", **dict(group)})


def _count(group: Any, codes: List[str]) -> Optional[str]:
    """The placeholder of the group's count (preprocess/cohorts.py), or None."""
    from preprocess.cohorts import counted_cohort
    if not isinstance(_value(group, "min_subjects"), int):
        return None
    cohort = counted_cohort(_typed_group(group), codes)
    return participants_placeholder(cohort) if cohort else None


def _counts_person_criteria(group: Any) -> bool:
    from preprocess.cohorts import counts_person_criteria
    return counts_person_criteria(_typed_group(group))


def _scan_conditions(augmented_question: Optional[str]) -> Tuple[Optional[List[str]], str]:
    """The scan conditions of the augmented question, or (None, reason).

    Every line of the resolved-filters block must be a diagnosis line (built
    here from the typed plan instead) or a scan line. Any other line, and any
    note outside the block (vocabulary miss, contradiction), is a condition
    the compiler does not know, so the plan is declined.
    """
    if not augmented_question:
        return [], ""
    for marker in ("[VOCABULARY MISS", "[Query note", "[DB MISS", "[Topics"):
        if marker in augmented_question:
            return None, f"augmented question has {marker.strip('[')}"
    lines = augmented_question.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith(_FILTER_HEADER))
    except StopIteration:
        return [], ""
    conditions: List[str] = []
    for line in lines[start + 1:]:
        if not line.strip():
            break
        if _DIAGNOSIS_LINE_RE.match(line):
            continue
        if _AGE_LINE_RE.match(line):
            continue
        match = _SCAN_LINE_RE.match(line)
        if not match:
            return None, f"filter line not supported: {line.strip()[:40]}"
        conditions.append((match.group("condition") or match.group("any_of")).strip())
    return conditions, ""


# Filter lines that are complete conditions: ANDed as they are.
_COMPLETE_LINE_RE = re.compile(
    r"^  (?:scan(?: task)? \"[^\"]*\""
    r"|scan any of \"[^\"]*\"(?:, \"[^\"]*\")+ \(alternatives, one is enough\)"
    r"|participant sex|participant age|participant sex and age"
    r"|not scan \"[^\"]*\"(?:, \"[^\"]*\")* \(complete(?:, only together)?\)"
    r"|species \(complete, no other species condition\)"
    r"|not diagnosis \"[^\"]*\" \(complete, datasets that record no diagnosis stay\)"
    r"|study design|age group [a-z ]+ \(complete, no other age condition\)"
    r"|topic \"[^\"]*\"|location \"[^\"]*\"|dataset text|dataset name|dataset size|publish date"
    r"): (?P<condition>.+)$")
_EXCLUDED_SCAN_LINE_RE = re.compile(r'^  not scan (?P<terms>"[^"]*"(?:, "[^"]*")*) \(complete', re.MULTILINE)
_HAVING_LINE_RE = re.compile(r"^  subject count: HAVING (?P<condition>.+?)(?: \[.*\])?$")
_IGNORED_LINE_RE = re.compile(r"^  not searchable \(add NO condition for these\): ")
_VOCAB_HINT_RE = re.compile(r"For free-text search use: (?P<hint>.+?)\]\s*$", re.MULTILINE)
_VOCAB_BLOCK_RE = re.compile(
    r"\[VOCABULARY MISS — these terms are not in the known concept vocabulary: (?P<fields>.*?)\. "
    r"Do NOT filter.*?\]", re.DOTALL)
_VOCAB_FIELD_RE = re.compile(r"(\w+): ((?:'(?:[^']|'')*'(?:, )?)+)")
_TEXT_MATCH_RE = re.compile(r"text_match\('(?:[^']|'')*'(?:, '[a-z]+')?\)")

# Named preprocessing outputs (bids_derivatives.pipeline: OpenNeuro
# Derivatives and the dataset's own derivatives/ folder). A request for
# "fMRIPrep" was searched as the README word: 53 of 365 correct answers.
_PIPELINES = {
    "fmriprep": ("fmriprep",), "mriqc": ("mriqc",), "xcpd": ("xcpd",), "xcp-d": ("xcpd",),
    "freesurfer": ("freesurfer",), "fitlins": ("fitlins",), "eeglab": ("eeglab",),
}
_PREPROCESSED_WORDS = frozenset({"preprocessed", "pre-processed", "preprocessing", "preproc"})
_PREPROCESSED_PIPELINES = ("fmriprep", "xcpd", "preprocessed", "preprocessed-data",
                           "preprocessing", "preproc")
_PIPELINE_FILLER = frozenset({"data", "dataset", "datasets", "with", "by", "using", "already",
                              "outputs", "output", "derivatives", "processed", "and", "or",
                              "available", "fmri"})


def _coded_participant(codes) -> str:
    """SQL: a participant of the dataset is coded with one of *codes*."""
    coded = compare_columns("p_cohort", diagnosis=OneOf(tuple(codes)))
    return query.sql(participants.has_row(coded, row="p_cohort"))


def derivatives_condition(description: Optional[str]) -> Optional[str]:
    """bids_derivatives for a description that only names preprocessing ("fMRIPrep", "preprocessed")."""
    words = [w for w in re.findall(r"[a-z][a-z0-9-]*", (description or "").lower())
             if w not in _PIPELINE_FILLER]
    if not words:
        return None
    pipelines: List[str] = []
    for word in words:
        if word in _PIPELINES:
            pipelines += _PIPELINES[word]
        elif word in _PREPROCESSED_WORDS:
            pipelines += _PREPROCESSED_PIPELINES
        else:
            return None
    return query.sql(derivatives.any_derivative(pipeline=OneOf(tuple(dict.fromkeys(pipelines)))))


def _filter_conditions(augmented_question: Optional[str], plan: Any,
                       ) -> Tuple[Optional[List[str]], List[str], str]:
    """(WHERE conditions, HAVING conditions, reason) from the filter block; None when declined."""
    text = augmented_question or ""
    for marker in ("[DB MISS",):
        if marker in text:
            return None, [], f"augmented question has {marker.strip('[')}"
    if "[Query note:" in text and "HARD CONTRADICTION" in text:
        return None, [], "augmented question has a contradiction"
    where: List[str] = []
    having: List[str] = []
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(_FILTER_HEADER)), None)
    derivatives = derivatives_condition(_value(plan, "description_search"))
    if start is not None:
        for line in lines[start + 1:]:
            if not line.strip():
                break
            if _DIAGNOSIS_LINE_RE.match(line) or _IGNORED_LINE_RE.match(line):
                continue  # diagnoses: built from the typed plan
            if line.startswith("[VOCABULARY MISS") or line.startswith("[Query note"):
                continue  # handled below / a soft warning
            match = _HAVING_LINE_RE.match(line)
            if match:
                having.append(match.group("condition").strip())
                continue
            match = _COMPLETE_LINE_RE.match(line)
            if not match:
                return None, [], f"filter line not supported: {_line_kind(line)}"
            condition = match.group("condition").strip()
            if derivatives and line.startswith("  dataset text: "):
                condition = derivatives  # the pipeline is a recorded fact, not a README word
                derivatives = None
            where.append(condition)
    if derivatives:
        where.append(derivatives)
    # Words the vocabulary does not know: the text search the block names for
    # each. Diagnoses are part of their group's condition (_group_condition).
    if "[VOCABULARY MISS" in text and not _VOCAB_BLOCK_RE.search(text):
        return None, [], "vocabulary miss not understood"
    for block in _VOCAB_BLOCK_RE.finditer(text):
        terms = [(field, term) for field, listed in _VOCAB_FIELD_RE.findall(block.group("fields"))
                 for term in re.findall(r"'((?:[^']|'')*)'", listed)]
        hint = _VOCAB_HINT_RE.search(block.group(0))
        # One search per term, ANDed; a term with other words is "(text_match(...) OR ...)".
        calls = top_level_and(hint.group("hint")) if hint else []
        if len(calls) != len(terms) or not all(_TEXT_MATCH_RE.search(call) for call in calls):
            return None, [], "vocabulary miss without a text search per term"
        for (field, term), call in zip(terms, calls):
            if field == "diagnosis":
                continue
            pipeline = derivatives_condition(term)
            if pipeline:
                where.append(pipeline)
            elif re.search(r"[_.]|\b(?:nii|gz|tsv|json|edf|bdf|set)\b", term):
                return None, [], "vocabulary miss names a file"
            else:
                where.append(call)
    return where, having, ""


def top_level_and(text: str) -> List[str]:
    """The parts of *text* joined by AND outside parentheses and quotes: the
    search of each term of a VOCABULARY MISS hint."""
    parts, depth, quoted, start = [], 0, False, 0
    for index, char in enumerate(text):
        if char == "'":
            quoted = not quoted
        elif not quoted and char in "()":
            depth += 1 if char == "(" else -1
        elif not quoted and depth == 0 and text.startswith(" AND ", index):
            parts.append(text[start:index].strip())
            start = index + len(" AND ")
    parts.append(text[start:].strip())
    return [part for part in parts if part]


def _has_unwritten_exclusion(scans: Iterable[Any], augmented_question: Optional[str]) -> bool:
    """True when a negated scan requirement has no "not scan" line.

    preprocess/ leaves the line out when it cannot state the exclusion
    (preprocess.fields.scans, Scans.excluded_lines), and drops a term that is also required.
    """
    def key(term: str) -> str:
        return " ".join(str(term).replace('"', "'").lower().split())

    written = {key(term) for match in _EXCLUDED_SCAN_LINE_RE.finditer(augmented_question or "")
               for term in re.findall(r'"([^"]*)"', match.group("terms"))}
    scans = list(scans)
    asked = {key(t) for scan in scans if _value(scan, "required", True) is True
             for t in _value(scan, "scan_terms", []) or []}
    for scan in scans:
        if _value(scan, "required", True) is True:
            continue
        terms = {key(t) for t in _value(scan, "scan_terms", []) or []} - asked
        if not terms or not terms <= written:
            return True
    return False


def _fixed_conditions(plan: Any) -> List[str]:
    """Conditions for plan fields that have no filter line."""
    conditions: List[str] = []
    if _value(plan, "doi_required"):
        # The dataset's own paper (bids_dataset_papers, role 'primary'), not d.doi:
        # that is the DOI of the dataset itself.
        conditions.append(query.sql(papers.has_primary_paper()))
    sessions = _value(plan, "min_sessions")
    if isinstance(sessions, int) and sessions > 1:
        # Every subject has at least N sessions, and some subject is named.
        fewer = exp.column("id", table="d").isin(query=file_metadata.subjects_with_fewer_sessions(sessions))
        conditions.append(query.sql(exp.not_(fewer)))
        conditions.append(query.sql(file_metadata.any_file(compare_columns("s2", subject=RECORDED), row="s2")))
    return conditions


# ── Sidecar values (metadata_filters) ────────────────────────────────────────

_SIDECAR_ROW = "sc"   # the file row of a sidecar condition
_BOUNDS: Dict[str, Callable[[float], Comparison]] = {">": Above, ">=": AtLeast, "<": Below, "<=": AtMost}
_RADIONUCLIDE_RE = re.compile(r"^\[?(?:(?P<el1>[a-z]{1,2})-?(?P<mass1>\d+)|(?P<mass2>\d+)-?(?P<el2>[a-z]{1,2}))\]?$",
                              re.IGNORECASE)


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


_TRUE_WORDS = frozenset({"true", "yes", "1", "1.0"})
_FALSE_WORDS = frozenset({"false", "no", "0", "0.0"})


def _flag(value: Any) -> Optional[bool]:
    """True or False for a true/false value as the model writes it; None for anything else."""
    word = str(value).strip().lower()
    return True if word in _TRUE_WORDS else False if word in _FALSE_WORDS else None


def _number_comparisons(field: SidecarField, operator: str, value: float) -> List[Comparison]:
    """The comparisons of a number; a nominal field strength as the range vendors record for it."""
    strength = FIELD_STRENGTH.recorded_range(value) if field is SidecarKey.MAGNETIC_FIELD_STRENGTH.value else None
    if strength is None:
        return [value] if operator == "=" else [_BOUNDS[operator](value)]
    low, high = strength
    ranges: Dict[str, List[Comparison]] = {"=": [AtLeast(low), AtMost(high)], ">=": [AtLeast(low)],
                                           ">": [Above(high)], "<": [Below(low)], "<=": [AtMost(high)]}
    return ranges[operator]


def _sidecar_file_conditions(field: SidecarField, asked: List[Tuple[str, Any]]
                             ) -> Tuple[Optional[List[exp.Expr]], str]:
    """The file conditions for the comparisons *asked* of one sidecar key: each
    one a file the dataset must have. Several '=' are alternatives ("GE or
    Philips"); a lower and an upper bound that leave values between them hold
    for one file, other bounds each for a file of their own ("below 1 T and at
    least 3 T": two scans)."""
    spec = field
    row = _SIDECAR_ROW
    operators = {operator for operator, _ in asked}
    if not operators <= {"=", *_BOUNDS}:
        return None, f"sidecar operator {sorted(operators - {'=', *_BOUNDS})[0]}"
    if spec.value is SidecarValue.FLAG:
        flags = {_flag(value) for _, value in asked}
        if operators != {"="} or None in flags or len(flags) != 1:
            return None, f"sidecar {spec.keys[0]} is true or false"
        # JSON true reads 'true'; a few sidecars write the string "True".
        flag = exp.Lower(this=file_metadata.sidecar_text(row, spec.keys))
        return [compare(flag, "true" if flags.pop() else "false")], ""
    if spec.value is SidecarValue.CHOICE:
        if operators != {"="} or not all(isinstance(value, str) and value.strip() for _, value in asked):
            return None, f"sidecar {spec.keys[0]} is one of its listed values"
        listed = exp.Lower(this=file_metadata.sidecar_text(row, spec.keys))
        return [compare(listed, OneOf(tuple(dict.fromkeys(value.strip().lower() for _, value in asked))))], ""
    if spec.value is not SidecarValue.NUMBER:
        if operators != {"="} or not all(isinstance(value, str) and value.strip() for _, value in asked):
            return None, f"sidecar {spec.keys[0]} compared as a number"
        text = file_metadata.sidecar_text(row, spec.keys)
        if spec.value is SidecarValue.TEXT:
            return [exp.or_(*(compare(text.copy(), Contains(value.strip())) for _, value in asked))], ""
        isotopes = []
        for _, value in asked:
            found = _RADIONUCLIDE_RE.match(value.strip())
            if not found:
                return None, "radionuclide not understood"
            element, mass = found.group("el1") or found.group("el2"), found.group("mass1") or found.group("mass2")
            isotopes.append(file_metadata.radionuclide_is(text.copy(), element, int(mass)))
        return [exp.or_(*isotopes)], ""
    numbers: List[Tuple[str, float]] = []
    for operator, raw in asked:
        number = _number(raw)
        if number is None:
            return None, f"sidecar {spec.keys[0]} compared with a text"
        numbers.append((operator, number))
    value = file_metadata.sidecar_number(row, spec.keys[0])

    def condition(comparisons: List[Comparison]) -> exp.Expr:
        return exp.and_(*(compare(value.copy(), c) for c in comparisons))

    equal = [n for operator, n in numbers if operator == "="]
    bounds = [(operator, n) for operator, n in numbers if operator != "="]
    if equal and bounds:
        return None, f"sidecar {spec.keys[0]} both equal and bounded"
    if equal:
        return [exp.or_(*(exp.Paren(this=condition(_number_comparisons(field, "=", n))) for n in equal))], ""
    lower = [(o, n) for o, n in bounds if o in (">", ">=")]
    upper = [(o, n) for o, n in bounds if o in ("<", "<=")]
    if len(lower) == 1 and len(upper) == 1 and lower[0][1] < upper[0][1]:
        return [condition(_number_comparisons(field, *lower[0]) + _number_comparisons(field, *upper[0]))], ""
    return [condition(_number_comparisons(field, o, n)) for o, n in bounds], ""


def _recording_files(plan: Any, resolved_terms: Iterable[Any]) -> Optional[exp.Expr]:
    """The files of the one recording the plan asks for (datatype, suffix or
    task codes of its terms); None when it asks for none or several."""
    required = [s for s in _value(plan, "scan_requirements", []) or [] if _value(s, "required", True) is True]
    if len(required) != 1:
        return None
    terms = {str(t).strip().casefold() for t in _value(required[0], "scan_terms", []) or []}
    codes: Dict[str, List[str]] = {}
    for item in resolved_terms or []:
        column = getattr(_value(item, "field"), "value", _value(item, "field"))
        if column not in ("datatype", "suffix", "task"):
            continue
        for term, found in (_value(item, "term_to_codes", {}) or {}).items():
            if str(term).strip().casefold() in terms:
                codes.setdefault(column, []).extend(c for c in found or [] if c not in codes.get(column, []))
    if not codes:
        return None
    return exp.or_(*(compare_columns(_SIDECAR_ROW, **{column: OneOf(tuple(found))})
                     for column, found in codes.items()))


def _sidecar_conditions(plan: Any, resolved_terms: Iterable[Any]) -> Tuple[Optional[List[str]], str]:
    """(conditions, reason) for the plan's sidecar values; None when declined.

    A setting of one kind of recording (repetition time, sampling rate) is
    compared on the files of the recording the plan asks for, and declined
    when it asks for none or several: field maps have short repetition times
    too. The scanner and the field strength hold for any file. Which keys are
    known, and how they compare: services/schema/sidecar_fields.py.
    """
    asked: Dict[SidecarField, List[Tuple[str, Any]]] = {}
    conditions: List[str] = []
    for item in _value(plan, "metadata_filters", []) or []:
        key = str(_value(item, "json_field", "") or "").strip()
        operator = _value(item, "operator")
        field = sidecar_fields.field(key)
        if operator in ("exists", "not_exists"):
            recorded = file_metadata.key_recorded(*(field.keys if field else (key,)))
            conditions.append(query.sql(recorded if operator == "exists" else exp.not_(recorded)))
            continue
        if field is None:
            return None, f"sidecar key {key} not known"
        asked.setdefault(field, []).append((str(operator), _value(item, "value")))
    for field, comparisons in asked.items():
        files = None
        if field.per_recording:
            files = _recording_files(plan, resolved_terms)
            if files is None:
                return None, f"sidecar {field.keys[0]} without one resolved recording"
        file_conditions, reason = _sidecar_file_conditions(field, comparisons)
        if file_conditions is None:
            return None, reason
        for condition in file_conditions:
            where = exp.and_(files.copy(), exp.Paren(this=condition)) if files is not None else condition
            conditions.append(query.sql(file_metadata.any_file(where, row=_SIDECAR_ROW)))
    return conditions, ""


# The column of each SortKey (llm/preprocess/plan.py). Every one exists for
# every dataset; NULLS LAST keeps datasets without the value at the end in
# both directions.
ORDER_COLUMNS: Dict[str, str] = {
    "subjects": "subject_count",
    "size": "d.size_bytes",
    "published": "d.publish_date",
    "downloads": "d.downloads",
    "views": "d.views",
    "name": "d.name",
}


def order_clause(ordering: Any) -> str:
    """ORDER BY (and LIMIT) for the plan's ordering; "" when it names no sort key.

    A limit without a sort key is left out: the page orders by relevance,
    and a LIMIT here would cut the result before that ranking.
    The search keeps a base query's own ORDER BY and LIMIT
    (sql_rewriter._has_top_level_order; the uncertain tier leaves it alone).
    """
    key = _value(ordering, "sort_key")
    key = getattr(key, "value", key)
    column = ORDER_COLUMNS.get(key) if key else None
    if column is None:
        return ""
    direction = "ASC" if _value(ordering, "direction", "DESC") == "ASC" else "DESC"
    clause = f"\nORDER BY {column} {direction} NULLS LAST, d.id"
    limit = _value(ordering, "limit")
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        clause += f"\nLIMIT {limit}"
    return clause


def compile_plan(plan: Any, resolved_terms: Iterable[Any],
                 augmented_question: Optional[str] = None) -> Compiled:
    """Compile the plan into SQL, or decline with the reason.

    Diagnosis groups are independent requirements; ``group_operator`` sets AND
    versus OR between them, the diagnoses within one group are alternatives.
    Everything else is ANDed.
    """
    resolved_terms = list(resolved_terms or [])  # read twice: diagnoses, recordings
    groups = _value(plan, "groups", []) or []
    operator = _value(plan, "group_operator", "AND")
    if operator not in {"AND", "OR"}:
        return _decline("unknown group operator")
    field = _unsupported_field(plan)
    if field:
        return _decline(f"plan field {field}")
    for group in groups:
        reason = _unsupported_group(group)
        if reason:
            return _decline(reason)
    cohorts = [g for g in groups if _quantifier(g) is not Quantifier.NONE]

    scans = _value(plan, "scan_requirements", []) or []
    for scan in scans:
        if _value(scan, "same_subject", False):
            # The scan lines do not say which requirement must hold per subject.
            return _decline("scan requirement is per subject")
    if _has_unwritten_exclusion(scans, augmented_question):
        return _decline("negated scan without a filter line")

    where, having, reason = _filter_conditions(augmented_question, plan)
    if where is None:
        return _decline(reason)
    vocabulary_scans = re.search(r"VOCABULARY MISS[^\]]*?\bscan: ", augmented_question or "")
    required_scans = [s for s in scans if _value(s, "required", True) is True]
    if required_scans and not vocabulary_scans and not any(
            f"{_objects.name} o2" in c for c in where if not c.startswith("NOT (")):
        return _decline("scan requirement without a resolved condition")

    resolved = _resolved_diagnoses(resolved_terms)
    cohort_conditions: List[str] = []
    for group in cohorts:
        if _empty(_value(group, "diagnosis_terms")):
            # "At least 40 participants over 50": the count; "all participants": no condition.
            count = _count(group, []) if _counts_person_criteria(group) else None
            if count:
                cohort_conditions.append(count)
            continue
        condition = _group_condition(group, resolved)
        if condition is None:
            return _decline("diagnosis term not resolved")
        if condition:
            cohort_conditions.append(condition)
    if operator == "OR" and cohort_conditions and len(cohort_conditions) < len(cohorts):
        # "patients or anyone": an alternative without a condition admits every dataset.
        return _decline("an alternative group has no condition")
    if cohort_conditions:
        joined = f" {operator} ".join(cohort_conditions)  # operator validated above
        where.append(f"({joined})" if len(cohort_conditions) > 1 else joined)

    where.extend(_fixed_conditions(plan))
    sidecar, reason = _sidecar_conditions(plan, resolved_terms)
    if sidecar is None:
        return _decline(reason)
    where.extend(sidecar)
    where = list(dict.fromkeys(where))
    order = order_clause(_value(plan, "ordering"))
    if not where and not having and not order:
        # Only an order may list every dataset ("the 10 largest datasets").
        return _decline("nothing to filter")
    sql = ("SELECT {{COLS}}\n"
           f"FROM {_datasets.name} d\n"
           f"{query.sql(file_metadata.files_join())}\n"
           + (f"WHERE {' AND '.join(where)}\n" if where else "")
           + "GROUP BY d.id"
           + (f"\nHAVING {' AND '.join(having)}" if having else "")
           + order)
    return Compiled(sql=sql)


def compile_participant_groups(plan: Any, resolved_terms: Iterable[Any],
                               augmented_question: Optional[str] = None) -> Optional[str]:
    """compile_plan(...).sql: the SQL, or ``None`` when the plan is declined."""
    return compile_plan(plan, resolved_terms, augmented_question).sql
