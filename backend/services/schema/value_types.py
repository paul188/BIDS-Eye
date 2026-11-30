"""
services/schema/value_types.py
------------------------------
What the values of a field are, named once: their valid range, their unit,
which value stands for "not recorded" and which comparisons make sense.
Facts only, with no imports from the database or the SQL side, so RAG/ and
LLM_preprocessor/ can use them too (like coded_fields.py).

Reading a value out of a condition: services/asked.py. Wording it for a
chip: services/results/display/values.py.

The comparisons are those that make sense for the values, not only those
the generated SQL has used so far: an age is never compared with LIKE, but
"30-year-olds" is age = 30 although the benchmark queries never asked it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import FrozenSet, Optional, Tuple


class Comparison(str, Enum):
    EQUAL = "="
    NOT_EQUAL = "<>"
    LESS = "<"
    AT_MOST = "<="
    GREATER = ">"
    AT_LEAST = ">="
    BETWEEN = "BETWEEN"
    IN = "IN"
    IS_NULL = "IS NULL"
    LIKE = "LIKE"          # LIKE and ILIKE
    TEXT_SEARCH = "@@"


_ORDERED = frozenset({Comparison.EQUAL, Comparison.NOT_EQUAL, Comparison.LESS, Comparison.AT_MOST,
                      Comparison.GREATER, Comparison.AT_LEAST, Comparison.BETWEEN,
                      Comparison.IS_NULL})


@dataclass(frozen=True)
class NumberType:
    """Numbers on one scale, compared by size."""
    unit: str
    low: Optional[float] = None    # the smallest valid value
    high: Optional[float] = None   # the largest valid value
    comparisons: FrozenSet[Comparison] = _ORDERED

    def valid(self, value: float) -> bool:
        return ((self.low is None or value >= self.low)
                and (self.high is None or value <= self.high))

    def clamped(self, low: Optional[float], high: Optional[float]) -> Tuple[float, float]:
        """[low, high] within the valid range, an open end at its limit."""
        floor = self.low if self.low is not None else float("-inf")
        ceiling = self.high if self.high is not None else float("inf")
        return (max(floor, low) if low is not None else floor,
                min(ceiling, high) if high is not None else ceiling)

    def is_whole_range(self, low: float, high: float) -> bool:
        """True when [low, high] leaves out no valid value."""
        return (self.low is None or low <= self.low) and (self.high is None or high >= self.high)


@dataclass(frozen=True)
class AgeType(NumberType):
    """Ages in years. The crawler drops ages outside the valid range
    (crawlers/openneuro-crawler/remote/openneuro_metadata.py keeps its own
    copy: it runs without the backend)."""
    # The age written for a participant whose age is not known (live database,
    # 2026-11-17: 33 of 35 participants of ds006559, every participant of the
    # multiband test datasets). It never counts as a recorded age.
    not_recorded: float = 0.0
    # Ages below this are shown in months ("6 months+").
    months_below: float = 1.0

    def recorded(self, value: float) -> bool:
        return value > self.not_recorded


AGE = AgeType(unit="years", low=0.0, high=120.0)
# The columns that hold an age: a participant's, and a dataset's youngest and oldest.
AGE_COLUMNS = ("age", "age_min", "age_max")
