"""
backend/vocabulary/concepts/file_formats.py
-------------------------------------------
The file formats of the vocabulary (value_mappings.yaml, section file_format):
what each format is called, the file extensions it stores
(bids_objects.extension) and the datatypes whose files use it.

A request names a format by extension (".bvec", "edf"), by name ("EEGLAB",
"BrainVision") or by what the files hold ("b-vectors"). The words only; no
SQL is written here.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Tuple

from vocabulary.vocabulary_lists import LISTS_DIR

_VOCABULARY = LISTS_DIR / "value_mappings.yaml"
SECTION = "file_format"


@dataclass(frozen=True)
class FileFormat:
    """One format entry; a group (is_group) has no extensions of its own."""
    key: str
    label: str
    short_label: str
    extensions: Tuple[str, ...]
    datatypes: Tuple[str, ...]
    broader: Tuple[str, ...]
    names: Tuple[str, ...]  # the label and every synonym, as written
    is_group: bool


def _entry(key: str, value: dict) -> FileFormat:
    synonyms = [s.get("term") if isinstance(s, dict) else s for s in value.get("synonyms") or []]
    label = value.get("label") or key.replace("_", " ")
    return FileFormat(
        key=key,
        label=label,
        short_label=value.get("short_label") or label,
        extensions=tuple(str(e).lower() for e in value.get("extensions") or []),
        datatypes=tuple(value.get("datatypes") or []),
        broader=tuple(value.get("broader") or []),
        names=tuple(str(n) for n in [label, *synonyms] if n),
        is_group=bool(value.get("is_group")),
    )


@lru_cache(maxsize=1)
def file_formats() -> Dict[str, FileFormat]:
    """Every entry of the section by key, in file order. Raises when the
    vocabulary cannot be read: the formats have no fallback."""
    import yaml
    data = yaml.safe_load(_VOCABULARY.read_text(encoding="utf-8")) or {}
    return {key: _entry(key, value) for key, value in (data.get(SECTION) or {}).items()}


def members(key: str) -> Tuple[FileFormat, ...]:
    """The formats under *key*: itself if it is a format, else every format
    below the group, at any depth."""
    formats = file_formats()
    found = []

    def walk(k: str) -> None:
        for entry in formats.values():
            if k in entry.broader:
                if entry.is_group:
                    walk(entry.key)
                elif entry not in found:
                    found.append(entry)

    entry = formats.get(key)
    if entry is not None and not entry.is_group:
        return (entry,)
    walk(key)
    return tuple(found)


def format_of_extension(extension: str) -> Optional[FileFormat]:
    """The format that stores files with *extension* (".EDF" or "edf"), else None."""
    wanted = "." + str(extension or "").strip().lower().lstrip(".")
    return next((f for f in file_formats().values() if wanted in f.extensions), None)


def all_extensions() -> Tuple[str, ...]:
    """Every extension the vocabulary lists, longest first (".nii.gz" before ".gz")."""
    return tuple(sorted({e for f in file_formats().values() for e in f.extensions},
                        key=lambda e: (-len(e), e)))
