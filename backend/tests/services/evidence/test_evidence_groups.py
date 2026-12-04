"""Which source group a piece of evidence belongs to (services/evidence/SCORING.md)."""

from __future__ import annotations

import dataclasses
import inspect

import pytest

pytest.importorskip("sqlglot")

from services.evidence.base import PieceOfEvidence, Source, SourceGroup, Strength  # noqa: E402
from services.evidence.confirmed import ConfirmedEvidence  # noqa: E402
from services.evidence.contradicted import ContradictedEvidence  # noqa: E402
from services.evidence.possible import PossibleNotRecordedEvidence  # noqa: E402
from services.evidence.probable import ProbableEvidence  # noqa: E402
from services.uncertain import classify  # noqa: E402  (loads every kind of evidence)

GROUPS = {
    SourceGroup.RECORDS: {Source.PARTICIPANTS, Source.FIELD, Source.FILES, Source.DERIVATIVES,
                          Source.SITES},
    SourceGroup.TEXT_FROM_DATASET: {Source.LABEL, Source.SHORT_TEXT, Source.SHORT_FIELDS,
                                   Source.TEXT, Source.README},
    SourceGroup.PAPER: {Source.PAPERS},
}
WITHOUT_GROUP = {Source.ASSUMED, Source.ASSUMED_ABSENT, Source.NOT_RECORDED}


def _kinds(base: type = PieceOfEvidence) -> set[type]:
    below = set(base.__subclasses__())
    return below.union(*(_kinds(kind) for kind in below))


def _default(kind: type, name: str) -> object:
    return next(f.default for f in dataclasses.fields(kind) if f.name == name)


def test_every_source_is_listed_once() -> None:
    listed = [source for sources in (*GROUPS.values(), WITHOUT_GROUP) for source in sources]
    assert len(listed) == len(set(listed))
    assert set(listed) == set(Source)
    assert set(GROUPS) == set(SourceGroup)


FAMILIES = {
    ConfirmedEvidence: Strength.CONFIRMED,
    ProbableEvidence: Strength.PROBABLE,
    PossibleNotRecordedEvidence: Strength.POSSIBLE,
    ContradictedEvidence: Strength.CONTRADICTED,
}


def test_every_kind_has_one_family_and_its_strength() -> None:
    """Each strength has one base class, which declares the card text
    (reason()) of its kinds. A kind outside them, or with another strength
    than its base, would be read wrongly by ClauseEvidence."""
    for kind in _kinds():
        if kind in FAMILIES:
            continue
        families = [family for family in FAMILIES if issubclass(kind, family)]
        assert len(families) == 1, kind
        assert _default(kind, "strength") == FAMILIES[families[0]], kind


@pytest.mark.parametrize("group, source", [(g, s) for g, sources in GROUPS.items() for s in sorted(sources)])
def test_source_group(group: SourceGroup, source: Source) -> None:
    assert source.group is group


@pytest.mark.parametrize("source", sorted(WITHOUT_GROUP))
def test_source_without_group_has_none(source: Source) -> None:
    assert source.group is None


def test_weaker_kinds_have_a_group() -> None:
    """Only weaker (probable) pieces are combined by group. ProbableParticipantsNotCountedEvidence
    has none: it must stay the only piece of its clause (test_patient_count.py)."""
    weaker = {kind for kind in _kinds() if not inspect.isabstract(kind)
              and _default(kind, "strength") == Strength.PROBABLE}
    grouped = set().union(*GROUPS.values())
    assert {kind for kind in weaker if _default(kind, "source") not in grouped} == {
        classify.ProbableParticipantsNotCountedEvidence}
