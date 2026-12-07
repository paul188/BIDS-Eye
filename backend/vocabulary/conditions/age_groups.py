"""The age groups of lists/age_groups.yaml, for the age filter and the README evidence.

criteria.py builds the filter from the groups a request may ask for;
text_evidence.py hands every group's words to the uncertain tier.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import yaml

from vocabulary.vocabulary_lists import LISTS_DIR

_PATH = LISTS_DIR / "age_groups.yaml"


@dataclass(frozen=True)
class AgeGroup:
    code: str
    low: float                  # inclusive
    high: Optional[float]       # exclusive; None = no upper bound
    words: Tuple[str, ...]      # what a dataset's text calls the group
    synonyms: Tuple[str, ...] = ()   # what the planner may write instead of the code
    covers: Tuple[str, ...] = ()     # groups inside this one
    evidence_only: bool = False      # README evidence only, never an age filter


def _strings(values) -> Tuple[str, ...]:
    return tuple(str(v).lower() for v in values or ())


def _load() -> Dict[str, AgeGroup]:
    with _PATH.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return {
        str(code): AgeGroup(str(code), float(entry["from"]),
                            float(entry["to"]) if entry.get("to") is not None else None,
                            _strings(entry["words"]), _strings(entry.get("synonyms")),
                            _strings(entry.get("covers")), bool(entry.get("evidence_only")))
        for code, entry in data.items()
    }


# Every group, in file order.
ALL_AGE_GROUPS: Dict[str, AgeGroup] = _load()

# The age from which a participant is an adult: where the adults group starts.
ADULT_AGE: int = int(ALL_AGE_GROUPS["adults"].low)
