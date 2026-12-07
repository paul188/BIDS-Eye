"""
services/uncertain/fields/age/patterns.py
---------------------------------------------
The words a dataset's text names an asked age range with: the age groups of
the vocabulary (vocabulary/lists/age_groups.yaml) that fit the range.
"""

from __future__ import annotations

from typing import List, Tuple

from vocabulary.conditions.age_groups import ALL_AGE_GROUPS, AgeGroup  # backend/vocabulary/ is on the path wherever the backend runs

from services.schema.value_types import AGE


_TOP = AGE.high if AGE.high is not None else float("inf")


def _span(group: AgeGroup) -> Tuple[float, float]:
    """The ages only this group covers: children 0-18 without infants and
    adolescents is 3-12, the ages its own words are about."""
    low, high = group.low, group.high if group.high is not None else _TOP
    for code in group.covers:
        inner = ALL_AGE_GROUPS[code]
        inner_high = inner.high if inner.high is not None else _TOP
        if inner.low <= low < inner_high:
            low = inner_high
        if inner.low < high <= inner_high:
            high = inner.low
    return low, high


def _fits(span: Tuple[float, float], low: float, high: float) -> bool:
    # The group must cover a good part of the asked range, or the asked
    # range a good part of the group: "60 and over" is not about adults
    # in general, "18 to 65" not about older adults.
    overlap = min(span[1], high) - max(span[0], low)
    needed = min((high - low) / 2, (span[1] - span[0]) / 2)
    return overlap > 0 and overlap >= needed


def age_group_words(low: float, high: float) -> List[str]:
    """README words for the age groups that fit [low, high].

    A group that covers others (children: infants and adolescents) stands
    for its own words and its own ages: "teenagers" says nothing about ages
    5 to 10, "children" nothing about 0 to 2.
    """
    if AGE.is_whole_range(low, high):
        return []
    words: List[str] = []
    for group in ALL_AGE_GROUPS.values():
        if not _fits(_span(group), low, high):
            continue
        inner_words = {word for code in group.covers for word in ALL_AGE_GROUPS[code].words}
        words.extend(word for word in group.words if word not in inner_words)
    return list(dict.fromkeys(words))
