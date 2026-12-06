"""
services/schema/sidecar_fields.py
---------------------------------
The sidecar keys a search compares (bids_objects.other_entities), and how.

The BIDS schema (bidsschematools, pinned in constraints.txt) says what each
of its ~450 metadata fields holds: a number and its unit, true/false, one of
a list of values, or free text. That decides the comparison, so a field
nobody listed by hand is searchable as soon as the schema has it.
sidecar_fields.yaml holds only what a person decided: fields that are no
search criterion (with the reason), keys outside the schema worth comparing,
fields of the scanner or site rather than of one recording, and how many
datasets record each field (for the planner prompt).

    field("RepetitionTime")      -> SidecarField(("RepetitionTime",), NUMBER, per_recording=True, unit="s")
    field("DeviceSerialNumber")  -> None   (reviewed: identifies one scanner)
    prompt_lines()               -> the planner's list of searchable keys

The few keys that need more than the schema says (a field strength is a
range, the scanner model has two spellings): value_types.SidecarKey.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

from vocabulary.vocabulary_lists import LISTS_DIR

from services.schema.value_types import SidecarField, SidecarKey, SidecarValue

_REVIEW = LISTS_DIR / "sidecar_fields.yaml"

# How the schema's types compare.
_KINDS = {"number": SidecarValue.NUMBER, "integer": SidecarValue.NUMBER, "boolean": SidecarValue.FLAG}


@dataclass(frozen=True)
class Known:
    """A searchable key with what the prompt says about it."""
    field: SidecarField
    datasets: int                  # datasets that record it (production snapshot in the YAML)
    datatypes: Tuple[str, ...]     # where it is recorded: 'func', 'eeg', …
    choices: Tuple[str, ...] = ()  # the schema's allowed values, for a CHOICE


def _schema_kind(entry: Mapping[str, Any]) -> Optional[SidecarValue]:
    """How a schema metadata entry's values compare; None for lists and objects."""
    kind = entry.get("type")
    if kind in _KINDS:
        return _KINDS[kind]
    if kind == "string":
        return SidecarValue.CHOICE if entry.get("enum") else SidecarValue.TEXT
    options = [option.get("type") for option in entry.get("anyOf", []) if isinstance(option, Mapping)]
    # "a number or 'n/a'" (SamplingFrequency, PowerLineFrequency), "a number or a
    # list of numbers" (FlipAngle): the number is what a search compares.
    if "number" in options or "integer" in options:
        return SidecarValue.NUMBER
    if options and all(option == "string" for option in options):
        return SidecarValue.TEXT
    return None


def _unit(entry: Mapping[str, Any]) -> str:
    units = [entry.get("unit")] + [o.get("unit") for o in entry.get("anyOf", []) if isinstance(o, Mapping)]
    return next((u for u in units if u), "")


@lru_cache(maxsize=1)
def _schema() -> Dict[str, Tuple[Optional[SidecarValue], str, Tuple[str, ...]]]:
    """{field name: (kind, unit, listed values)} of the BIDS schema's metadata fields.

    A name can have several entries: EchoTime (a number or a list, unit in the
    field-map variant), SamplingFrequency (and its NIRS variant). The entry
    named like the field decides the kind; the unit is the first any of them gives.
    """
    from bidsschematools import schema
    entries: Dict[str, List[Tuple[str, Mapping[str, Any]]]] = {}
    for schema_key, entry in schema.load_schema().objects.metadata.items():
        entries.setdefault(entry["name"], []).append((schema_key, entry))
    fields = {}
    for name, found in entries.items():
        main = next((entry for key, entry in found if key == name), found[0][1])
        unit = _unit(main) or next((_unit(entry) for _, entry in found if _unit(entry)), "")
        fields[name] = (_schema_kind(main), unit, tuple(map(str, main.get("enum") or ())))
    return fields


@lru_cache(maxsize=1)
def review() -> Dict[str, Any]:
    with _REVIEW.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@lru_cache(maxsize=1)
def _known() -> Dict[str, Known]:
    """{key in lower case: Known} of every searchable key."""
    decided = review()
    skipped = {key.lower() for key in decided.get("not_searched") or {}}
    any_file = {key.lower() for key in decided.get("any_file") or []}
    unit_fixes = decided.get("unit_fixes") or {}
    counts = decided.get("datasets") or {}
    entries: Dict[str, Tuple[str, SidecarValue, str, Tuple[str, ...]]] = {}
    for name, (kind, unit, choices) in _schema().items():
        if kind is not None and name.lower() not in skipped:
            entries[name] = (name, kind, unit_fixes.get(name, unit), choices)
    for name, extra in (decided.get("added") or {}).items():
        entries[name] = (name, SidecarValue(extra["value"]), extra.get("unit", ""), ())

    known: Dict[str, Known] = {}
    for name, kind, unit, choices in entries.values():
        special = SidecarKey.named(name)
        count = counts.get(name) or {}
        if special is not None:
            field = special.value
        else:
            # Tied to the recording asked for when the key means something in
            # several kinds (a repetition time of fMRI runs and of field maps);
            # a key of one kind (a PET tracer) holds for any of the dataset's
            # files. Unknown spread: tied, the safe side.
            datatypes = count.get("datatypes")
            spread = len(datatypes) > 1 if datatypes else True
            field = SidecarField((name,), kind, per_recording=spread and name.lower() not in any_file, unit=unit)
        known[name.lower()] = Known(field, int(count.get("datasets", 0)), tuple(count.get("datatypes") or ()),
                                    choices)
    for member in SidecarKey:   # also the keys outside the schema
        for key in member.value.keys:
            if key.lower() not in known:
                count = counts.get(member.value.keys[0]) or {}
                known[key.lower()] = Known(member.value, int(count.get("datasets", 0)),
                                           tuple(count.get("datatypes", ())))
    return known


def field(key: str) -> Optional[SidecarField]:
    """How the sidecar *key* (any case) is compared; None for a key that is no search criterion."""
    found = _known().get(str(key or "").strip().lower())
    return found.field if found else None


def stored_keys() -> Tuple[str, ...]:
    """Every spelling of every searchable key, sorted: the keys
    bids_sidecar_values holds (services/schema/sidecar_values.py)."""
    return tuple(sorted({key for known in _known().values() for key in known.field.keys}))


def searchable(min_datasets: int = 1) -> List[Known]:
    """The searchable keys recorded by at least *min_datasets* datasets, most recorded first."""
    unique = {k.field.keys[0]: k for k in _known().values()}
    return sorted((k for k in unique.values() if k.datasets >= min_datasets),
                  key=lambda k: (-k.datasets, k.field.keys[0]))


_UNIT_WORDS = {"s": "seconds", "ms": "milliseconds", "Hz": "Hz", "degree": "degrees", "mm": "mm", "T": "tesla"}
_KIND_WORDS = {SidecarValue.NUMBER: "number", SidecarValue.TEXT: "text", SidecarValue.FLAG: "true/false",
               SidecarValue.RADIONUCLIDE: "isotope"}


def prompt_lines() -> List[str]:
    """One line per searchable key with enough datasets, for the planner:
    "RepetitionTime: number in seconds (func, anat, fmap; 957 datasets)"."""
    lines = []
    for known in searchable(int(review().get("min_datasets_in_prompt", 5))):
        spec = known.field
        if spec.value is SidecarValue.CHOICE:
            what = "one of " + ", ".join(f"'{c}'" for c in known.choices)
        else:
            what = _KIND_WORDS[spec.value]
            if spec.unit:
                what += f" in {_UNIT_WORDS.get(spec.unit, spec.unit)}"
        where = ", ".join(known.datatypes[:4])
        lines.append(f"{spec.keys[0]}: {what} ({where}; {known.datasets} datasets)")
    return lines
