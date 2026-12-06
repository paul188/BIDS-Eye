"""
services/uncertain/fields/age/patterns.py
---------------------------------------------
The words a dataset's text names an asked age range with: the age groups of
the vocabulary (text_evidence.age_groups) that fit the range, and those of
the groups entirely outside it.
"""

from __future__ import annotations

from typing import List

import text_evidence  # backend/vocabulary/ is on the path wherever the backend runs

from services.schema.value_types import AGE


def age_group_words(low: float, high: float) -> List[str]:
    """README words for the age groups that overlap [low, high]."""
    if AGE.is_whole_range(low, high):
        return []
    words: List[str] = []
    for group_low, group_high, group_words in text_evidence.age_groups():
        # The group must cover a good part of the asked range, or the asked
        # range a good part of the group: "60 and over" is not about adults
        # in general, "18 to 65" not about older adults.
        overlap = min(group_high, high) - max(group_low, low)
        needed = min((high - low) / 2, (group_high - group_low) / 2)
        if overlap > 0 and overlap >= needed:
            words.extend(group_words)
    return list(dict.fromkeys(words))


def other_age_group_words(low: float, high: float) -> List[str]:
    """README words for the age groups entirely outside [low, high]."""
    if AGE.is_whole_range(low, high):
        return []
    words: List[str] = []
    for group_low, group_high, group_words in text_evidence.age_groups():
        if min(group_high, high) - max(group_low, low) <= 0:
            words.extend(group_words)
    return list(dict.fromkeys(words))
