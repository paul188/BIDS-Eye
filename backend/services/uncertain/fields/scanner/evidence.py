"""
services/uncertain/fields/scanner/evidence.py
-------------------------------------------------
Scanner metadata in the dataset's own text: the field strength, vendor and
model a condition asks of the sidecar JSON (an EXISTS on bids_objects), and
their probable form when the sidecars do not record them ("acquired on a 3T
Siemens Prisma"; the patterns: patterns.py).

Not a SoftField: the values are recorded with the files, not in a column,
so a condition is taken apart and rebuilt branch by branch (sidecar).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

try:  # sqlglot is a backend dependency; keep the module importable without it
    from sqlglot import exp
except ImportError:  # pragma: no cover
    exp = None  # type: ignore[assignment]

from services import asked
from services.evidence.branches import confirming_evidence
from services.fulltext.text_search import Clause
from services.evidence.contradicted import ContradictedInFileTablesEvidence
from services.evidence.possible import PossibleNotRecordedEvidence
from services.evidence.probable import ProbableNamedInTextEvidence
from services.schema.value_types import FIELD_STRENGTH
from services.sources import dataset_text, file_metadata, query
from services.uncertain.conditions import ClauseEvidence, possible_enabled
from services.uncertain.fields.scanner.conditions import asked_key, exists_selects, file_rows
from services.uncertain.fields.scanner.patterns import field_strength_regex, strength_tsquery, value_tsquery


FIELD_STRENGTH_KEY = FIELD_STRENGTH.key
# How a result card names each key.
_SIDECAR_LABELS = {FIELD_STRENGTH_KEY: "field strength", "Manufacturer": "scanner manufacturer",
                   asked.SCANNER_MODEL_KEYS[0]: "scanner model"}


def sidecar(clause: Clause, alias: str) -> Optional[ClauseEvidence]:
    """A field strength, manufacturer or model condition with its text venue.

    Confirmed: the sidecars hold the value (as asked). Probably relevant: no
    file of the dataset records the key and its own text names the value, with
    the condition's file part still required ("7T fMRI": fMRI files). A
    recorded value that does not fit excludes the dataset, whatever the README
    says.
    """
    node = clause.node
    key = asked_key(node)
    if key is None:
        return None
    selects = exists_selects(node)
    if not selects:
        return None
    rows = [r for s in selects if (r := file_rows(s, alias)) is not None]
    if len(rows) < len(selects):
        return None
    if len({tuple(query.sql(part) for part in r[2]) for r in rows}) > 1:
        return None   # branches on different files: no single file part

    # Each branch's matching datasets, computed once (the condition is read
    # in the candidate filter and again for its evidence).
    lookups = [file_metadata.datasets_with_files(inner, files + sidecar) for inner, sidecar, files, _ in rows]
    confirmed = [exp.column("id", table=alias).isin(query=lookup.select) for lookup in lookups]
    inner, _, files, columns = rows[0]
    file_select = None
    if files:
        with_files = file_metadata.datasets_with_files(inner, files, columns)
        file_select = with_files.select
        lookups.append(with_files)
    ctes = [(lookup.cte[0], query.sql(lookup.cte[1])) for lookup in lookups if lookup.cte]

    strengths: Tuple[float, ...] = ()
    values: Tuple[str, ...] = ()
    if key == FIELD_STRENGTH_KEY:
        strengths = tuple(asked.field_strengths(node))
        if not field_strength_regex(strengths, postgres=True):
            return None
    else:
        values = tuple(asked.sidecar_values(node, key))
        if not (values and value_tsquery(key, values)):
            return None
    named = ProbableScannerValueNamedEvidence(key=key, strengths=strengths, values=values, file_set=file_select,
                              alias=alias)
    as_generated = query.sql(exp.or_(*(exp.Paren(this=c) for c in confirmed)) if len(confirmed) > 1
                             else confirmed[0])
    return ClauseEvidence(kind="sidecar", sql=as_generated, ctes=tuple(ctes),
                          confirming=confirming_evidence(clause, alias), evidence=(
        ContradictedInFileTablesEvidence(named.key_recorded()),
        named,
        PossibleNotInFileMetadataEvidence(_SIDECAR_LABELS[key]),
    ))


@dataclass(frozen=True)
class ProbableScannerValueNamedEvidence(ProbableNamedInTextEvidence):
    """Probable, for scanner fields: no file records the sidecar *key*, and
    the dataset's own text names an asked value: one of *strengths* (tesla) for the field strength,
    else one of *values* (a manufacturer or model)."""
    key: str = ""
    strengths: Tuple[float, ...] = ()
    values: Tuple[str, ...] = ()
    # SELECT of the datasets that have the files the condition asks for
    # ("7T fMRI": fMRI files); None when it asks for no particular files.
    file_set: Optional[exp.Select] = None

    def sql(self) -> Optional[str]:
        return query.sql(self.condition())

    def condition(self) -> exp.Condition:
        """The dataset's text names the value, and it has the files asked for."""
        if self.key == FIELD_STRENGTH_KEY:
            pattern = field_strength_regex(self.strengths, postgres=True)
            assert pattern is not None
            # The indexed words first: the regex then reads a few hundred texts.
            text = dataset_text.matches_pattern(pattern, strength_tsquery(self.strengths), alias=self.alias)
        else:
            words = value_tsquery(self.key, self.values)
            assert words is not None
            text = dataset_text.has_words(words, alias=self.alias)
        if self.file_set is not None:
            # The files the condition asks for ("7T fMRI": fMRI files).
            text = exp.and_(text, exp.column("id", table=self.alias).isin(query=self.file_set.copy()))
        return text

    def key_recorded(self) -> str:
        """SQL: some file of the dataset records the key."""
        recorded = file_metadata.key_recorded(*asked.key_spellings(self.key), alias=self.alias)
        # Whether the key is recorded matters only where the text names the
        # value: checked for those few datasets, not for every candidate
        # (6.6 ms per dataset on the live objects table, 11 s for one
        # question). The same states while there is no 'possible' level;
        # with it, every candidate.
        named_first = exp.Paren(this=exp.and_(exp.Paren(this=self.condition()), recorded))
        return query.sql(recorded if possible_enabled() else named_first)

    def reason(self) -> str:
        named = (" or ".join(FIELD_STRENGTH.shown(s) for s in self.strengths) if self.key == FIELD_STRENGTH_KEY
                 else " or ".join(self.values))
        not_recorded = PossibleNotInFileMetadataEvidence(_SIDECAR_LABELS[self.key]).reason()
        return f"{not_recorded}; the title, description or README names {named}"


@dataclass(frozen=True)
class PossibleNotInFileMetadataEvidence(PossibleNotRecordedEvidence):
    """Possible, for scanner fields: no file records the key, and the text
    does not name the value: "field strength not in the file metadata".
    *what*: how a card names the key ("field strength")."""

    def reason(self) -> str:
        return f"{self.what} not in the file metadata"
