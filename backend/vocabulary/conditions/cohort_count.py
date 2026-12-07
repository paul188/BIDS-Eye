"""
backend/vocabulary/conditions/cohort_count.py
-------------------
"At least N participants who are X": count the participants for whom every
criterion of the group holds, not the participants of the dataset.

"At least 40 patients with Parkinson's disease over 50" is one group with
two criteria that hold for the same 40 people. Each criterion is read from a
participant row:

  diagnosis  bids_participants.diagnosis holds a canonical code, or a group
             column of participants.tsv kept in bids_participants.extra
             ("Group": "PD") holds one of the names the vocabulary lists for
             the code (group_labels.py, from value_mappings.yaml)
  age        bids_participants.age, in years, against the bounds of the group
  sex        bids_participants.sex, a standard code (remote/participant_codes.py)

The SQL model, or the plan compiler, writes a placeholder,

    participants_with('diagnosis parkinsons_disease,pd; age above 50') >= 40

and the backend expands it (expand) into a count of the rows that meet all
criteria. The older form patients_with('<codes>') >= N (diagnosis only) is
still read: stored translations hold it. The uncertain tier
(backend/services/uncertain/tier.py) gives the condition three outcomes:

  confirmed     at least N participant rows meet every criterion
  uncertain     the rows that meet them, the rows that leave one unrecorded
                and the subjects without a row could still make N (possible_sql)
  excluded      not even that many

Only [a-z0-9_,.; ] appears inside the quotes of the placeholder, so it
survives being copied by a language model.

Whatever reads the query afterwards (the uncertain tier, the filter chips)
finds the expanded count with find(), on the syntax tree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

from vocabulary.concepts.group_labels import GROUP_KEYS, control_labels, labels_for
from sqlglot import exp

from services.schema.tables import datasets as _datasets, participants as _participants  # backend/ is on the path wherever RAG runs
from services.sources import file_metadata, participants, query
from services.sources.comparisons import (NOT_RECORDED, RECORDED, Above, AtLeast, AtMost, Below, OneOf,
                                          compare, compare_columns)
from services.sources.expressions import literal

# The participant rows of the expanded count. find() knows the count by it:
# the model's own count of coded rows has the same shape under another alias.
ALIAS = "cohort_n"

_CODE_RE = re.compile(r"^[a-z0-9_]+$")

LowerBound = Union[Above, AtLeast]
UpperBound = Union[Below, AtMost]


class Quantifier(str, Enum):
    """How many of the dataset's participants a group means."""
    SOME = "some"   # at least one, or at least min_subjects
    ALL  = "all"    # every participant
    NONE = "none"   # no participant


class Part(str, Enum):
    """The criteria a placeholder names, by the word that starts each."""
    DIAGNOSIS = "diagnosis"
    AGE = "age"
    SEX = "sex"


# The words of an age bound in a placeholder, and the bound each makes.
BOUND_WORDS: Dict[str, Type] = {"above": Above, "at_least": AtLeast, "below": Below, "at_most": AtMost}

PLACEHOLDER_RE = re.compile(
    r"(?P<kind>participants_with|patients_with)\(\s*'(?P<spec>[a-z0-9_,.; ]+)'\s*\)\s*(?P<op>>=|>)\s*(?P<n>\d+)",
    re.IGNORECASE,
)


def valid_codes(codes: Sequence[str]) -> List[str]:
    return list(dict.fromkeys(c for c in (str(c).strip().lower() for c in codes) if _CODE_RE.fullmatch(c)))


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(float(value))


@dataclass(frozen=True)
class Cohort:
    """The participants a group counts: who each of them is, and how many."""
    minimum: int
    codes: Tuple[str, ...] = ()           # any of these diagnoses; () when none is asked
    low: Optional[LowerBound] = None      # age
    high: Optional[UpperBound] = None
    sex: Optional[str] = None             # standard code

    def __post_init__(self) -> None:
        object.__setattr__(self, "codes", tuple(valid_codes(self.codes)))

    @property
    def criteria(self) -> bool:
        """The group says who its participants are (a bare count is the dataset's size)."""
        return bool(self.codes or self.low or self.high or self.sex)

    def spec(self) -> str:
        """The text inside the placeholder's quotes."""
        parts = []
        if self.codes:
            parts.append(f"{Part.DIAGNOSIS.value} {','.join(self.codes)}")
        bounds = [f"{word} {_number(bound.value)}" for bound in (self.low, self.high) if bound is not None
                  for word, kind in BOUND_WORDS.items() if isinstance(bound, kind)]
        if bounds:
            parts.append(f"{Part.AGE.value} {' '.join(bounds)}")
        if self.sex:
            parts.append(f"{Part.SEX.value} {self.sex}")
        return "; ".join(parts)


def placeholder(cohort: Cohort) -> Optional[exp.Expr]:
    """participants_with('<spec>') >= n; None for a count without criteria or
    a sex code that cannot be written."""
    if cohort.minimum < 1 or not cohort.criteria:
        return None
    if cohort.sex is not None and not _CODE_RE.fullmatch(cohort.sex):
        return None
    call = exp.Anonymous(this="participants_with", expressions=[exp.Literal.string(cohort.spec())])
    return exp.GTE(this=call, expression=exp.Literal.number(int(cohort.minimum)))


def is_placeholder(node: Any) -> bool:
    """*node* is a placeholder as placeholder() writes it: participants_with('<spec>') >= n
    (or the older patients_with)."""
    if not (isinstance(node, exp.GTE) and isinstance(node.this, exp.Anonymous)
            and node.this.name.lower() in ("participants_with", "patients_with")):
        return False
    arguments, minimum = node.this.expressions, node.expression
    return (len(arguments) == 1 and isinstance(arguments[0], exp.Literal) and arguments[0].is_string
            and isinstance(minimum, exp.Literal) and str(minimum.this).isdigit())


def parse(spec: str, minimum: int, *, codes_only: bool = False) -> Optional[Cohort]:
    """The cohort of a placeholder's text; None for text it cannot be (a model's slip).

    *codes_only*: the older patients_with('<codes>'), a list of diagnosis codes.
    """
    if codes_only:
        listed = valid_codes(spec.split(","))
        return Cohort(minimum, tuple(listed)) if listed else None
    codes: List[str] = []
    low: Optional[LowerBound] = None
    high: Optional[UpperBound] = None
    sex: Optional[str] = None
    for part in filter(None, (p.strip() for p in spec.lower().split(";"))):
        word, _, rest = part.partition(" ")
        words = rest.split()
        if word == Part.DIAGNOSIS.value and len(words) == 1:
            codes = valid_codes(words[0].split(","))
        elif word == Part.AGE.value and words and len(words) % 2 == 0:
            for name, value in zip(words[::2], words[1::2]):
                kind = BOUND_WORDS.get(name)
                try:
                    bound = kind(float(value)) if kind else None
                except ValueError:
                    return None
                if isinstance(bound, (Above, AtLeast)):
                    low = bound
                elif isinstance(bound, (Below, AtMost)):
                    high = bound
                else:
                    return None
        elif word == Part.SEX.value and len(words) == 1 and _CODE_RE.fullmatch(words[0]):
            sex = words[0]
        else:
            return None
    cohort = Cohort(minimum, tuple(codes), low, high, sex)
    return cohort if cohort.criteria else None


def _label_match(row: str, labels: Sequence[str]) -> exp.Exists:
    """True when a group column of the participant row holds one of *labels*."""
    return participants.group_label_in(row, GROUP_KEYS, labels)


def _has_diagnosis(row: str, codes: Sequence[str]) -> exp.Expr:
    has_it: exp.Expr = compare_columns(row, diagnosis=OneOf(tuple(codes)))
    labels = labels_for(codes)
    if labels:
        has_it = exp.Paren(this=exp.or_(has_it, _label_match(row, labels)))
    return has_it


def _meets(cohort: Cohort, row: str) -> exp.Expr:
    """The participant row *row* meets every criterion of *cohort*."""
    parts: List[exp.Expr] = []
    if cohort.codes:
        parts.append(_has_diagnosis(row, cohort.codes))
    for bound in (cohort.low, cohort.high):
        if bound is not None:
            parts.append(compare(exp.column("age", table=row), bound))
    if cohort.sex:
        parts.append(compare_columns(row, sex=cohort.sex))
    return exp.and_(*parts)


def _could_meet(cohort: Cohort, row: str) -> exp.Expr:
    """No criterion of *cohort* is known to fail for the participant row *row*:
    each holds, or the row does not record it."""
    parts: List[exp.Expr] = []
    if cohort.codes:
        named = labels_for(cohort.codes)
        recognised = named + [c for c in control_labels() if c not in named]
        unknown = exp.and_(compare_columns(row, diagnosis=NOT_RECORDED), exp.not_(_label_match(row, recognised)))
        parts.append(exp.Paren(this=exp.or_(_has_diagnosis(row, cohort.codes), unknown)))
    bounds = [compare(exp.column("age", table=row), b) for b in (cohort.low, cohort.high) if b is not None]
    if bounds:
        parts.append(exp.Paren(this=exp.or_(compare_columns(row, age=NOT_RECORDED), exp.and_(*bounds))))
    if cohort.sex:
        parts.append(exp.Paren(this=exp.or_(compare_columns(row, sex=NOT_RECORDED),
                                            compare_columns(row, sex=cohort.sex))))
    return exp.and_(*parts)


def confirmed_sql(cohort: Cohort, alias: str = "d") -> str:
    """At least *cohort.minimum* participant rows of the dataset meet every criterion."""
    count = participants.participant_count(_meets(cohort, ALIAS), row=ALIAS, alias=alias)
    return query.sql(exp.GTE(this=count, expression=literal(int(cohort.minimum))))


def diagnosis_alone_open_sql(cohort: Cohort, alias: str = "d") -> str:
    """At least *cohort.minimum* participant rows record no diagnosis and meet
    every other criterion: of the count, only who has the diagnosis is open."""
    named = labels_for(cohort.codes)
    recognised = named + [c for c in control_labels() if c not in named]
    row = "cohort_o"
    parts: List[exp.Expr] = [compare_columns(row, diagnosis=NOT_RECORDED),
                             exp.not_(_label_match(row, recognised))]
    parts += [compare(exp.column("age", table=row), b) for b in (cohort.low, cohort.high) if b is not None]
    if cohort.sex:
        parts.append(compare_columns(row, sex=cohort.sex))
    count = participants.participant_count(exp.and_(*parts), row=row, alias=alias)
    return query.sql(exp.GTE(this=count, expression=literal(int(cohort.minimum))))


def possible_sql(cohort: Cohort, alias: str = "d", subject_count: Optional[exp.Expr] = None) -> str:
    """The count cannot be ruled out: the rows that meet the criteria or leave
    one unrecorded, and the subjects without a participant row, make at least
    *cohort.minimum*. With an age asked and no age in any row, the dataset's
    stated age range (d.age_min, d.age_max) must not rule it out either.

    *subject_count*: a stored count of the dataset's subjects, when the database has one.
    """
    open_rows = participants.participant_count(_could_meet(cohort, "cohort_k"), row="cohort_k", alias=alias)
    rows = participants.row_count(row="cohort_r", alias=alias)
    subjects = subject_count or file_metadata.subject_count(row="cohort_s", alias=alias)
    without_row = exp.Greatest(this=exp.Paren(this=exp.Sub(this=subjects, expression=rows)),
                               expressions=[literal(0)])
    parts: List[exp.Expr] = [exp.GTE(this=exp.Add(this=open_rows, expression=without_row),
                                     expression=literal(int(cohort.minimum)))]
    if cohort.low is not None or cohort.high is not None:
        no_age = exp.not_(participants.has_row(compare_columns("cohort_a", age=RECORDED),
                                               row="cohort_a", alias=alias))
        ruled_out = []
        if cohort.low is not None:   # the oldest is too young
            oldest = exp.column(_datasets.c.age_max.name, table=alias)
            ruled_out.append(exp.and_(compare(oldest, RECORDED), exp.not_(compare(oldest.copy(), cohort.low))))
        if cohort.high is not None:  # the youngest is too old
            youngest = exp.column(_datasets.c.age_min.name, table=alias)
            ruled_out.append(exp.and_(compare(youngest, RECORDED), exp.not_(compare(youngest.copy(), cohort.high))))
        parts.append(exp.not_(exp.Paren(this=exp.and_(no_age, exp.Paren(this=exp.or_(*ruled_out))))))
    return query.sql(exp.Paren(this=exp.and_(*parts)))


def expand(sql: str, alias: str = "d") -> str:
    """Replace every participants_with(...) and patients_with(...) placeholder by its count."""
    def replace(match: re.Match) -> str:
        n = int(match.group("n")) + (1 if match.group("op") == ">" else 0)
        cohort = parse(match.group("spec"), n, codes_only=match.group("kind").lower() == "patients_with")
        return confirmed_sql(cohort, alias) if cohort else match.group(0)
    return PLACEHOLDER_RE.sub(replace, sql)


def find(node: Any) -> Optional[Cohort]:
    """The count confirmed_sql() wrote, read from the syntax tree *node*, else None.

    Its shape: (SELECT COUNT(DISTINCT cohort_n.participant_id) FROM
    bids_participants AS cohort_n WHERE <criteria on cohort_n>) >= n.
    """
    while isinstance(node, exp.Paren):
        node = node.this
    if not isinstance(node, exp.GTE):
        return None
    count, minimum = node.this, node.expression
    if not (isinstance(count, exp.Subquery) and isinstance(count.this, exp.Select)
            and isinstance(minimum, exp.Literal) and not minimum.is_string
            and str(minimum.this).isdigit()):
        return None
    select = count.this
    source = select.args.get("from") or select.args.get("from_")
    table = source.this if source is not None else None
    if not (isinstance(table, exp.Table) and table.name == _participants.name
            and table.alias == ALIAS):
        return None
    where = select.args.get("where")
    if where is None:
        return None

    def own(column: Any, name: str) -> bool:
        return isinstance(column, exp.Column) and column.table == ALIAS and column.name == name

    codes: List[str] = []
    for found in where.find_all(exp.In):
        if own(found.this, "diagnosis"):
            codes = valid_codes([e.name for e in found.expressions if isinstance(e, exp.Literal) and e.is_string])
    low: Optional[LowerBound] = None
    high: Optional[UpperBound] = None
    sex: Optional[str] = None
    for compared in where.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ):
        value = compared.expression
        if own(compared.this, "age") and isinstance(value, exp.Literal) and not value.is_string:
            number = float(value.this)
            if isinstance(compared, exp.GT):
                low = Above(number)
            elif isinstance(compared, exp.GTE):
                low = AtLeast(number)
            elif isinstance(compared, exp.LT):
                high = Below(number)
            elif isinstance(compared, exp.LTE):
                high = AtMost(number)
        elif own(compared.this, "sex") and isinstance(compared, exp.EQ) and isinstance(value, exp.Literal):
            sex = value.name
    cohort = Cohort(int(minimum.this), tuple(codes), low, high, sex)
    return cohort if cohort.criteria else None
