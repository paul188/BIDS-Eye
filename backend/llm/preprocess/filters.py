"""The filters of a search as data: what augment.py decided, line by line.

augment.py builds a Filters; the SQL model receives it as text
(Filters.render), while the plan compiler and the SQL rewriter
(search_pipeline/compile/) read the objects. Nobody parses the text back.

A FilterLine is one condition on the datasets, a note (ContradictionNote,
VocabularyMissNote, DbMissNote) tells the SQL model something about the
lines. Filters.entries keeps both in the order the text shows them.

A condition is a sqlglot expression, built as a tree (SqlWriter,
services/sources/grammar.py, the vocabulary). SQL text is still read once
(tests write lines that way); the text the SQL model reads is rendered from
the tree (services/sources/query.written).
"""
from __future__ import annotations

from enum import Enum
from typing import Annotated, Dict, List, Optional, Tuple, Union

import sqlglot
from vocabulary.conditions.join_registry import build_join_context_block as _build_join_context_block
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer
from sqlglot import exp
from sqlglot.errors import SqlglotError

from . import service_layer_imports as _services


class FilterKind(str, Enum):
    """What a filter line is about. The value is the label's first words;
    the query log names a line the compiler declines by it."""
    SCAN = "scan"
    SCAN_ANY_OF = "scan any of"
    NOT_SCAN = "not scan"
    DIAGNOSIS = "diagnosis"
    NOT_DIAGNOSIS = "not diagnosis"
    NO_PARTICIPANT = "no participant"
    PARTICIPANT_SEX = "participant sex"
    PARTICIPANT_AGE = "participant age"
    PARTICIPANT_SEX_AND_AGE = "participant sex and age"
    PARTICIPANT_COUNT = "participants"
    SUBJECT_COUNT = "subject count"
    TOPIC = "topic"
    AUTHORS = "author names"
    FUNDING = "funding sources"
    INSTITUTION = "institution"
    NOT_INSTITUTION = "not institution"
    LOCATION = "location"
    DATASET_TEXT = "dataset text"
    NOT_SEARCHABLE = "not searchable"
    DATASET_NAME = "dataset name"
    DATASET_SIZE = "dataset size"
    PUBLISH_DATE = "publish date"
    STUDY_DESIGN = "study design"
    SPECIES = "species"
    AGE_GROUP = "age group"


class UnreadableConditionError(Exception):
    """A filter condition that is no SQL sqlglot can read."""


def written(condition: exp.Expr) -> str:
    """*condition* as the SQL model reads it (services/sources/query.written)."""
    return _services.sources().query.written(condition)


def read_sql(text: str) -> exp.Expr:
    """SQL text a condition builder wrote, as a tree."""
    try:
        return sqlglot.parse_one(text, read="postgres")
    except SqlglotError as error:
        raise UnreadableConditionError(f"{error}: {text}") from error


def any_of(*conditions: exp.Expr | str) -> exp.Expr:
    """(a OR b ...); a single condition as it is."""
    trees = [read_sql(c) if isinstance(c, str) else c for c in conditions]
    return trees[0] if len(trees) == 1 else exp.paren(exp.or_(*trees, copy=False))


def all_of(*conditions: exp.Expr | str) -> exp.Expr:
    """a AND b ...; a single condition as it is."""
    trees = [read_sql(c) if isinstance(c, str) else c for c in conditions]
    return trees[0] if len(trees) == 1 else exp.and_(*trees, copy=False)


def _expression(value: object) -> Optional[exp.Expr]:
    """*value* as a condition: SQL text is parsed, empty text is no condition."""
    if value is None or isinstance(value, exp.Expr):
        return value
    if not isinstance(value, str):
        raise UnreadableConditionError(f"not a condition: {value!r}")
    return read_sql(value) if value.strip() else None


def _written_or_none(condition: Optional[exp.Expr]) -> Optional[str]:
    return written(condition) if condition is not None else None


# A condition field of a model: SQL text is read once, the dump is the written text.
ConditionField = Annotated[Optional[exp.Expr], BeforeValidator(_expression),
                           PlainSerializer(_written_or_none, return_type=Optional[str])]


def _quoted(term: str) -> str:
    """*term* in double quotes, its own double quotes made single."""
    return '"' + term.replace('"', "'") + '"'


class FilterLine(BaseModel):
    """One condition on the datasets.

    Lines without SQL have no condition: NO_PARTICIPANT and AUTHORS/FUNDING
    carry words (the participants in words; the exact stored names),
    NOT_SEARCHABLE its phrases in terms.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    kind: FilterKind
    condition: ConditionField = None
    words: List[str] = Field(default_factory=list)   # NO_PARTICIPANT, AUTHORS, FUNDING: in place of SQL
    terms: List[str] = Field(default_factory=list)   # the user's words the line is about
    group: Optional[Tuple[int, int]] = None           # DIAGNOSIS: (this group, number of groups)
    minimum: Optional[int] = None                     # PARTICIPANT_COUNT: at least this many

    def sql(self) -> str:
        """The condition as the SQL model reads it; "" for a line without SQL."""
        return written(self.condition) if self.condition is not None else ""

    def label(self) -> str:
        kind, terms = self.kind, self.terms
        if kind is FilterKind.SCAN:
            return f"scan {_quoted(terms[0])}"
        if kind is FilterKind.SCAN_ANY_OF:
            return ("scan any of " + ", ".join(map(_quoted, terms))
                    + " (alternatives, one is enough)")
        if kind is FilterKind.NOT_SCAN:
            together = "complete, only together" if len(terms) > 1 else "complete"
            return f"not scan {', '.join(map(_quoted, terms))} ({together})"
        if kind is FilterKind.DIAGNOSIS and self.group:
            return f"diagnosis (participant group {self.group[0]} of {self.group[1]}, every group is required)"
        if kind is FilterKind.NOT_DIAGNOSIS:
            return f"not diagnosis {_quoted(terms[0])} (complete, datasets that record no diagnosis stay)"
        if kind is FilterKind.NO_PARTICIPANT:
            return "no participant (write this condition: no row of bids_participants of the dataset has all of these)"
        if kind is FilterKind.PARTICIPANT_COUNT:
            return (f"participants (at least {self.minimum} participants who meet all criteria of "
                    "the group; complete, add no other count of participants or subjects)")
        if kind is FilterKind.TOPIC:
            return f"topic {_quoted(terms[0])}"
        if kind in (FilterKind.AUTHORS, FilterKind.FUNDING):
            return f"{kind.value} (exact DB strings)"
        if kind in (FilterKind.INSTITUTION, FilterKind.NOT_INSTITUTION, FilterKind.LOCATION):
            return f"{kind.value} {_quoted(terms[0])}"
        if kind is FilterKind.NOT_SEARCHABLE:
            return "not searchable (add NO condition for these)"
        if kind is FilterKind.SPECIES:
            return "species (complete, no other species condition)"
        if kind is FilterKind.AGE_GROUP:
            return f"age group {terms[0]} (complete, no other age condition)"
        return kind.value

    def body(self, ref: Optional[str] = None) -> str:
        """What follows the label: the condition, or *ref*'s filter_line() call in its place."""
        condition = reference(ref) if ref else self.sql()
        if self.kind is FilterKind.SUBJECT_COUNT:
            return f"HAVING {condition} [apply this HAVING clause on the outer query, not in a subquery]"
        if self.kind is FilterKind.NOT_SEARCHABLE:
            return "; ".join(dict.fromkeys(self.terms))
        if self.kind is FilterKind.NO_PARTICIPANT:
            return "; ".join(self.words)
        if self.kind in (FilterKind.AUTHORS, FilterKind.FUNDING):
            return ", ".join(self.words)
        if ref and self.kind in _SCAN_KINDS:
            codes = self.file_codes()
            if codes:
                return f"{condition}  (codes: {codes})"
        return condition

    def file_codes(self) -> str:
        """The datatype, suffix and task codes the condition compares with,
        "suffix 't1_weighted_mri'"; "" when there are none. A query shape the
        line does not fit (every subject has X and Y) needs them."""
        found: Dict[str, List[str]] = {}
        if self.condition is None:
            return ""
        for column in self.condition.find_all(exp.Column):
            if column.name not in _FILE_CODE_COLUMNS:
                continue
            parent = column.parent
            if isinstance(parent, exp.EQ):
                values = [parent.expression if parent.this is column else parent.this]
            elif isinstance(parent, exp.In) and parent.this is column:
                values = list(parent.expressions)
            else:
                continue
            codes = found.setdefault(column.name, [])
            codes.extend(v.this for v in values
                         if isinstance(v, exp.Literal) and v.is_string and v.this not in codes)
        return "; ".join(f"{name} " + ", ".join(f"'{c}'" for c in codes)
                         for name, codes in found.items() if codes)

    def render(self, ref: Optional[str] = None) -> str:
        """The line as the SQL model reads it; with *ref*, the condition is named, not shown."""
        prefix = f"{ref} " if ref else ""
        return f"  {prefix}{self.label()}: {self.body(ref)}"


# The macro the SQL model writes for a filter line it uses, filter_line('F2');
# search_pipeline/compile/filter_refs.py puts the line's condition in its place.
REFERENCE_FUNCTION = "filter_line"

_SCAN_KINDS = frozenset({FilterKind.SCAN, FilterKind.SCAN_ANY_OF, FilterKind.NOT_SCAN})
_FILE_CODE_COLUMNS = frozenset({"datatype", "suffix", "task"})


def reference(ref: str) -> str:
    """The call the SQL model writes for the line named *ref*: filter_line('F2')."""
    return f"{REFERENCE_FUNCTION}('{ref}')"


class ContradictionNote(BaseModel):
    """Resolved codes that cannot hold together (join_registry.check_contradictions)."""
    hard: List[str]
    soft: List[str]

    def render(self) -> str:
        parts = ([f"HARD CONTRADICTION — {' | '.join(self.hard)}"] if self.hard else []) + (
            [f"WARNING — {' | '.join(self.soft)}"] if self.soft else [])
        return "[Query note: " + " ".join(parts) + "]"


class MissedTerm(BaseModel):
    """A term the vocabulary does not know, with the text search that stands in for it."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    field: str
    term: str
    search: ConditionField = None   # its text_match(); None when nothing searchable is left


class VocabularyMissNote(BaseModel):
    """Terms the vocabulary does not know: no coded column may be filtered for them."""
    missed: List[MissedTerm]

    def searches(self) -> List[exp.Expr]:
        """The text search of each term, once each, in order."""
        found: Dict[str, exp.Expr] = {}
        for m in self.missed:
            if m.search is not None:
                found.setdefault(written(m.search), m.search)
        return list(found.values())

    def render(self) -> str:
        by_field: Dict[str, List[str]] = {}
        for m in self.missed:
            by_field.setdefault(m.field, []).append(m.term)
        listed = "; ".join(f"{field}: {', '.join(repr(t) for t in terms)}" for field, terms in by_field.items())
        searches = self.searches()
        hint = (" For free-text search use: " + " AND ".join(map(written, searches))) if searches else ""
        return ("[VOCABULARY MISS — these terms are not in the known concept vocabulary: " + listed
                + ". Do NOT filter bids_participants.diagnosis or bids_objects.task/datatype/suffix "
                "for these terms — those columns store canonical codes, not free text." + hint + "]")


class DbMissNote(BaseModel):
    """Codes the vocabulary knows that no dataset has."""
    codes: Dict[str, List[str]]   # field → codes

    def render(self) -> str:
        listed = "; ".join(f"{field}: {', '.join(repr(c) for c in dict.fromkeys(codes))}"
                           for field, codes in self.codes.items())
        return ("[DB MISS — resolved codes with zero rows in the database: " + listed
                + ". These terms resolve in the vocabulary but have no patient/scan data yet. "
                "Omit these codes from EXISTS filters entirely — do not include them in "
                "IN (...) lists or = comparisons. If a broader parent code is available "
                "(e.g. 'anxiety_disorder' when children like 'panic_disorder' are missing), "
                "use the parent code instead.]")


Entry = Union[FilterLine, ContradictionNote, VocabularyMissNote, DbMissNote]

_HEADER = "[Resolved DB filters — copy each filter expression verbatim into the SQL WHERE clause]"
_REF_HEADER = ("[Resolved DB filters — each line is named F1, F2, ...: write filter_line('F1') where "
               "its condition belongs; the system puts the condition in its place]")


class Filters(BaseModel):
    """The filter lines and notes of one search, in the order the text shows them."""
    entries: List[Entry] = Field(default_factory=list)

    @property
    def lines(self) -> List[FilterLine]:
        return [e for e in self.entries if isinstance(e, FilterLine)]

    def of(self, *kinds: FilterKind) -> List[FilterLine]:
        return [line for line in self.lines if line.kind in kinds]

    def has(self, *kinds: FilterKind) -> bool:
        return bool(self.of(*kinds))

    @property
    def vocabulary_miss(self) -> Optional[VocabularyMissNote]:
        return next((e for e in self.entries if isinstance(e, VocabularyMissNote)), None)

    @property
    def db_miss(self) -> Optional[DbMissNote]:
        return next((e for e in self.entries if isinstance(e, DbMissNote)), None)

    @property
    def contradiction(self) -> Optional[ContradictionNote]:
        return next((e for e in self.entries if isinstance(e, ContradictionNote)), None)

    def conditions(self) -> List[exp.Expr]:
        """Every condition: the lines', then the vocabulary-miss searches."""
        found = [line.condition for line in self.lines if line.condition is not None]
        miss = self.vocabulary_miss
        return found + (miss.searches() if miss else [])

    def named(self) -> Dict[str, FilterLine]:
        """The lines with a condition by their names, F1, F2, ... in the order shown.
        The SQL model refers to them as filter_line('F1') (render with refs)."""
        with_condition = [line for line in self.lines if line.condition is not None]
        return {f"F{number}": line for number, line in enumerate(with_condition, start=1)}

    def render(self, summary: str, refs: bool = False) -> str:
        """The text the SQL model receives: the join paths, the filters, then *summary*.

        *refs*: each line with a condition shows its name and filter_line()
        call instead of its SQL (switch FILTER_REFS)."""
        if not self.entries:
            return summary
        names = {id(line): name for name, line in self.named().items()} if refs else {}
        block = "\n".join(entry.render(names.get(id(entry))) if isinstance(entry, FilterLine)
                          else entry.render() for entry in self.entries)
        header = _REF_HEADER if refs else _HEADER
        return f"{_build_join_context_block()}\n\n{header}\n{block}\n\n{summary}"
