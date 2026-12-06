"""The count of a participant group: "at least 40 patients over 50".

A group with a minimum and criteria is counted as one cohort
(backend/vocabulary/cohort_count.py): the participants that meet all its
criteria at once. Its age and sex are then part of the count; no separate
"some participant is over 50" condition is written for them (rag.py).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

from cohort_count import Cohort, LowerBound, UpperBound
from participant_codes import sex_code

from . import service_layer_imports as _services
from .plan import ParticipantGroup


def age_bounds(group: ParticipantGroup) -> Tuple[Optional[LowerBound], Optional[UpperBound]]:
    """(lower, upper) age bound of the group as comparisons; None for no bound."""
    comparisons = _services.sources().comparisons
    low: Optional[LowerBound] = None
    high: Optional[UpperBound] = None
    if group.age_min is not None:
        low = (comparisons.Above(group.age_min) if group.age_min_exclusive
               else comparisons.AtLeast(group.age_min))
    if group.age_max is not None:
        high = (comparisons.Below(group.age_max) if group.age_max_exclusive
                else comparisons.AtMost(group.age_max))
    return low, high


def sex_of(group: ParticipantGroup) -> Optional[str]:
    """The one standard sex code of the group, else None."""
    codes = {code for term in group.sex if (code := sex_code(term))}
    return next(iter(codes)) if len(codes) == 1 else None


def counts_person_criteria(group: ParticipantGroup) -> bool:
    """The group's count holds its age and sex: "at least 40 participants over 50"."""
    if group.quantifier != "some" or group.min_subjects is None:
        return False
    return group.age_min is not None or group.age_max is not None or sex_of(group) is not None


def counted_cohort(group: ParticipantGroup, diagnosis_codes: Sequence[str]) -> Optional[Cohort]:
    """The cohort the group counts, or None when the group has no minimum or
    names nobody ("at least 50 subjects" is the size of the dataset).

    *diagnosis_codes*: the codes the group's diagnosis terms resolved to,
    healthy-control terms left out.
    """
    if group.quantifier != "some" or group.min_subjects is None:
        return None
    low, high = age_bounds(group)
    cohort = Cohort(group.min_subjects, tuple(diagnosis_codes), low, high, sex_of(group))
    return cohort if cohort.criteria else None
