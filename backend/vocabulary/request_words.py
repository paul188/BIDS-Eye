"""Words of a request that are not what to search for (request_words.yaml).

    request           "standard", "suitable": describe the request, never searched
    ambiguous         "deep", "training": dropped unless a neighbour is content
    wish_phrases      "machine learning", "publicly available": cut out whole
    joining           "a", "of", "for"
    around_*          filler around an age group, a species or a recording kind
    recording_kinds   "fmri", "eeg", "t1w"

Without the file every list is empty: all words are then searched.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Pattern, Sequence

import yaml

log = logging.getLogger(__name__)

_WORDS_PATH = Path(__file__).resolve().parent / "request_words.yaml"


@dataclass(frozen=True)
class RequestWords:
    request: frozenset
    ambiguous: frozenset
    wish_phrases: Optional[Pattern[str]]
    joining: frozenset
    around_age_group: frozenset
    around_species: frozenset
    recording_kinds: frozenset
    around_recording: frozenset


def _words(values: Optional[Sequence[str]]) -> frozenset:
    return frozenset(str(v).strip().lower() for v in values or () if str(v).strip())


def _phrase_pattern(phrases: Optional[Sequence[str]]) -> Optional[Pattern[str]]:
    # Longest first; a space in a phrase also matches a hyphen.
    parts = sorted({str(p).strip().lower() for p in phrases or () if str(p).strip()}, key=len, reverse=True)
    if not parts:
        return None
    alternatives = "|".join(r"[ -]".join(re.escape(w) for w in p.split()) for p in parts)
    return re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def words() -> RequestWords:
    """The lists of request_words.yaml."""
    try:
        data = yaml.safe_load(_WORDS_PATH.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        log.warning("request words not read from %s (%s): every word is searched", _WORDS_PATH, exc)
        data = {}
    around = _words(data.get("around_a_term"))
    return RequestWords(
        request=_words(data.get("request")),
        ambiguous=_words(data.get("ambiguous")),
        wish_phrases=_phrase_pattern(data.get("wish_phrases")),
        joining=_words(data.get("joining")),
        around_age_group=around | _words(data.get("around_age_group")),
        around_species=around | _words(data.get("around_species")),
        recording_kinds=_words(data.get("recording_kinds")),
        around_recording=_words(data.get("around_recording")),
    )
