"""Objects the tests set up: database_stats states, participant groups."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Optional

from services.schema.tables import OPTIONAL_DATASET_COLUMNS
from services.database_stats.database_stats import ColumnCoverage


def full_coverage(columns: Collection[str]) -> ColumnCoverage:
    """Coverage in which exactly *columns* are filled in every dataset."""
    unknown = set(columns) - set(OPTIONAL_DATASET_COLUMNS)
    if unknown:
        raise ValueError(f"not optional dataset columns: {sorted(unknown)}")
    return ColumnCoverage(total=1, filled=dict.fromkeys(columns, 1))


def participant_group(name: str = "g", quantifier: str = "some", *, diagnosis: Collection[str] = (),
                      sex: Collection[str] = (), handedness: Collection[str] = (),
                      age_min: Optional[float] = None, age_max: Optional[float] = None,
                      min_subjects: Optional[int] = None):
    """A ParticipantGroup with one criterion per argument given."""
    from preprocess import ParticipantCriterion, ParticipantGroup
    criteria = [ParticipantCriterion(attribute=attribute, terms=list(terms))
                for attribute, terms in (("diagnosis", diagnosis), ("sex", sex), ("handedness", handedness))
                if terms]
    if age_min is not None or age_max is not None:
        criteria.append(ParticipantCriterion(attribute="age", min=age_min, max=age_max))
    return ParticipantGroup(group_name=name, quantifier=quantifier, criteria=criteria,
                            min_subjects=min_subjects)


def codes_by_field(*parts: Mapping[str, Mapping[str, list]]) -> dict:
    """Several field → term → codes mappings as one; the terms of one field merged."""
    merged: dict = {}
    for part in parts:
        for field, term_to_codes in part.items():
            merged.setdefault(field, {}).update(term_to_codes)
    return merged
