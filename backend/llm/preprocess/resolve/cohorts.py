"""The count of a participant group: "at least 40 patients over 50".

A group with a minimum and criteria is counted as one cohort
(backend/vocabulary/conditions/cohort_count.py): the participants that meet all its
criteria at once. Its age and sex are then part of the count; no separate
"some participant is over 50" condition is written for them (rag.py).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

from vocabulary.conditions.cohort_count import Cohort, LowerBound, Quantifier, UpperBound
from vocabulary.concepts.participant_codes import sex_code

from .. import service_layer_imports as _services
from ..plan import ParticipantAttribute, ParticipantGroup


def age_bounds(group: ParticipantGroup) -> Tuple[Optional[LowerBound], Optional[UpperBound]]:
    """(lower, upper) age bound of the group as comparisons; None for no bound."""
    comparisons = _services.sources().comparisons
    low: Optional[LowerBound] = None
    high: Optional[UpperBound] = None
    age = group.age()
    if age and age.min is not None:
        low = comparisons.Above(age.min) if age.min_exclusive else comparisons.AtLeast(age.min)
    if age and age.max is not None:
        high = comparisons.Below(age.max) if age.max_exclusive else comparisons.AtMost(age.max)
    return low, high


def sex_of(group: ParticipantGroup) -> Optional[str]:
    """The one standard sex code of the group, else None."""
    codes = {code for term in group.terms(ParticipantAttribute.SEX) if (code := sex_code(term))}
    return next(iter(codes)) if len(codes) == 1 else None


def counts_person_criteria(group: ParticipantGroup) -> bool:
    """The group's count holds its age and sex: "at least 40 participants over 50"."""
    if group.quantifier is not Quantifier.SOME or group.min_subjects is None:
        return False
    return group.age() is not None or sex_of(group) is not None


def counted_cohort(group: ParticipantGroup, diagnosis_codes: Sequence[str]) -> Optional[Cohort]:
    """The cohort the group counts, or None when the group has no minimum or
    names nobody ("at least 50 subjects" is the size of the dataset).

    *diagnosis_codes*: the codes the group's diagnosis terms resolved to,
    healthy-control terms left out.
    """
    if group.quantifier is not Quantifier.SOME or group.min_subjects is None:
        return None
    low, high = age_bounds(group)
    cohort = Cohort(group.min_subjects, tuple(diagnosis_codes), low, high, sex_of(group))
    return cohort if cohort.criteria else None
