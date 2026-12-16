"""
backend/vocabulary/concepts/licenses.py
---------------------------------------
The standard license a dataset's License field names (lists/licenses.yaml).
Uploaders write that field freely, so it is compared without capitals,
spaces and punctuation. Only what result cards show: the search compares the
stored text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Dict, Optional, Tuple

from vocabulary.vocabulary_lists import LISTS_DIR

_LIST = LISTS_DIR / "licenses.yaml"
# Some uploaders paste a paragraph; a tooltip shows its start.
_MAX_QUOTE = 300


@dataclass(frozen=True)
class License:
    label: str
    meaning: str
    url: Optional[str] = None


@dataclass(frozen=True)
class _Licenses:
    by_text: Dict[str, License]
    by_link: Tuple[Tuple[str, License], ...]
    not_stated: License
    other: License


def _folded(text: str) -> str:
    """Lower case, with everything but letters, digits and the point of a
    version number ("4.0") as single spaces."""
    return " ".join(re.sub(r"(?<!\d)\.|\.(?!\d)|[^\w.]|_", " ", text.casefold()).split())


def _license(entry: dict) -> License:
    return License(entry["label"], entry["meaning"], entry.get("url"))


@lru_cache(maxsize=1)
def _licenses() -> _Licenses:
    import yaml
    data = yaml.safe_load(_LIST.read_text(encoding="utf-8"))
    by_text: Dict[str, License] = {}
    for entry in [*data["licenses"], data["not_stated"]]:
        for text in entry["texts"]:
            known = by_text.setdefault(_folded(text), _license(entry))
            if known.label != entry["label"]:
                raise ValueError(f"{_LIST.name}: {text!r} is listed for {known.label} and {entry['label']}")
    return _Licenses(
        by_text=by_text,
        by_link=tuple((link, _license(entry)) for entry in data["licenses"] for link in entry.get("links", [])),
        not_stated=_license(data["not_stated"]),
        other=_license(data["other"]),
    )


def license_of(field: Optional[str]) -> License:
    """What the License field *field* says, as a card shows it. Text that is
    not listed is quoted, never guessed at."""
    licenses = _licenses()
    written = " ".join((field or "").split())
    folded = _folded(written)
    if not folded:
        return licenses.not_stated
    if folded in licenses.by_text:
        return licenses.by_text[folded]
    linked = {found for link, found in licenses.by_link if link in written.casefold()}
    if len(linked) == 1:
        return linked.pop()
    quote = written if len(written) <= _MAX_QUOTE else written[:_MAX_QUOTE].rstrip() + "…"
    return replace(licenses.other, meaning=f"{licenses.other.meaning} “{quote}”")
