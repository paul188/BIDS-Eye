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

import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable, FrozenSet, List, Optional, Tuple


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


@dataclass(frozen=True)
class FieldStrengthType(NumberType):
    """Scanner field strengths in tesla, as the file sidecars record them."""
    key: str = "MagneticFieldStrength"   # the sidecar key (bids_objects.other_entities)
    # The strengths scanners are sold at: a range asks for those inside it.
    nominal: Tuple[float, ...] = ()
    symbol: str = "T"

    def nominal_allowed(self, allows: Callable[[float], bool]) -> List[float]:
        return [value for value in self.nominal if allows(value)]

    def written(self, value: float) -> str:
        """As a README writes it, one word: "7T", "1.5T"."""
        return f"{value:g}{self.symbol}"

    def shown(self, value: float) -> str:
        """As a card shows it: "7 T"."""
        return f"{value:g} {self.symbol}"

    def number_forms(self, value: float) -> List[str]:
        """How a text writes the number: 7 as "7" and "7.0", 1.5 also as "1,5"."""
        number = f"{value:g}"
        forms = [number, f"{value:.1f}"]
        if "." in number:
            forms.append(number.replace(".", ","))
        return list(dict.fromkeys(forms))

    def written_value(self, phrase: str) -> Optional[float]:
        """The strength a phrase names on its own ("7T", "7 tesla", "1.5-Tesla"), else None."""
        found = _STRENGTH_PHRASE_RE.match(phrase)
        return float(found.group(1)) if found else None

    def recorded_range(self, value: float) -> Optional[Tuple[float, float]]:
        """The recorded values that mean the nominal strength *value*, halfway
        to its neighbours: vendors write 2.89 for 3 T and 6.98 for 7 T.
        None when *value* is not a nominal strength."""
        if value not in self.nominal:
            return None
        index = self.nominal.index(value)
        below = self.nominal[index - 1] if index > 0 else 2 * value - self.nominal[index + 1]
        above = self.nominal[index + 1] if index + 1 < len(self.nominal) else 2 * value - self.nominal[index - 1]
        return ((value + below) / 2, (value + above) / 2)


_STRENGTH_PHRASE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*-?\s*(?:t|tesla)\s*$", re.IGNORECASE)

FIELD_STRENGTH = FieldStrengthType(
    unit="tesla", low=0.0, nominal=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 4.7, 7.0, 9.4, 10.5, 11.7, 14.0))


class SidecarValue(str, Enum):
    """How the values under a sidecar key compare."""
    NUMBER = "number"              # a measure: <, <=, =, >=, >
    TEXT = "text"                  # a name: contains the asked word, in any case
    RADIONUCLIDE = "radionuclide"  # an isotope, written 'C11', '11C', '[11C]' or 'C-11'


@dataclass(frozen=True)
class SidecarField:
    """A key of the file sidecars (bids_objects.other_entities)."""
    keys: Tuple[str, ...]       # the BIDS key first, then other spellings read with it
    value: SidecarValue
    # A setting of one kind of recording: the repetition time of the fMRI runs,
    # not of the field maps (those have short ones too).
    per_recording: bool = False


class SidecarKey(Enum):
    """The sidecar keys a search compares values of."""
    MAGNETIC_FIELD_STRENGTH = SidecarField((FIELD_STRENGTH.key,), SidecarValue.NUMBER)
    MANUFACTURER = SidecarField(("Manufacturer",), SidecarValue.TEXT)
    # BIDS names the scanner model ManufacturersModelName; DICOM, and a few
    # datasets' sidecars, ManufacturerModelName (production 2026-11-18: 1,093
    # datasets the first, 52 the second, 48 of them on files without the first).
    SCANNER_MODEL = SidecarField(("ManufacturersModelName", "ManufacturerModelName"), SidecarValue.TEXT)
    SOFTWARE_VERSIONS = SidecarField(("SoftwareVersions",), SidecarValue.TEXT)
    STATION_NAME = SidecarField(("StationName",), SidecarValue.TEXT)
    TRACER_NAME = SidecarField(("TracerName",), SidecarValue.TEXT)
    TRACER_RADIONUCLIDE = SidecarField(("TracerRadionuclide",), SidecarValue.RADIONUCLIDE)
    REPETITION_TIME = SidecarField(("RepetitionTime",), SidecarValue.NUMBER, per_recording=True)
    ECHO_TIME = SidecarField(("EchoTime",), SidecarValue.NUMBER, per_recording=True)
    FLIP_ANGLE = SidecarField(("FlipAngle",), SidecarValue.NUMBER, per_recording=True)
    SAMPLING_FREQUENCY = SidecarField(("SamplingFrequency",), SidecarValue.NUMBER, per_recording=True)
    MULTIBAND_FACTOR = SidecarField(("MultibandAccelerationFactor",), SidecarValue.NUMBER,
                                    per_recording=True)

    @classmethod
    def named(cls, key: str) -> Optional["SidecarKey"]:
        """The member one of whose keys is *key*, in any case; None for another key."""
        wanted = key.strip().lower()
        return next((member for member in cls
                     if wanted in (k.lower() for k in member.value.keys)), None)
