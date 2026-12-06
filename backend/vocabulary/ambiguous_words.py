"""
ambiguous_words.py
------------------
Words that mean different things in dataset texts, from the ambiguous_words
section of value_mappings.yaml: "bipolar" is mostly a bipolar EOG channel or
montage, seldom the disorder; "MS" mostly milliseconds.

Per word, its senses, each with
  cues    words of a request that pick the sense ("disorder", "electrode")
  marks   phrases a dataset text shows the sense with ("bipolar disorder",
          "bipolar montage")
and listed_for, the vocabulary codes whose term the word is, with the sense
those codes mean.

Used where the word would be searched alone: a loose term cut down to it
(services/fulltext/tsquery.py), a diagnosis's one-word synonym
(text_terms.diagnosis_alternatives); and as a line for the language models
that plan the search and judge the results (hint).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, Optional, Tuple

log = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class Sense:
    name: str
    meaning: str
    cues: Tuple[str, ...]
    marks: Tuple[str, ...]


@dataclass(frozen=True)
class AmbiguousWord:
    word: str
    senses: Tuple[Sense, ...]
    # "section:code" → the name of the sense that code means
    listed_for: Tuple[Tuple[str, str], ...]

    def sense(self, name: str) -> Optional[Sense]:
        return next((sense for sense in self.senses if sense.name == name), None)

    def listed_sense(self, section: str, code: str) -> Optional[Sense]:
        """The sense the vocabulary code means by the word; None if not listed for it."""
        name = dict(self.listed_for).get(f"{section}:{code}")
        return self.sense(name) if name else None

    def picked(self, words: Iterable[str]) -> Optional[Sense]:
        """The one sense the cue words among *words* pick; None for none or several."""
        given = {w for word in words for w in _WORD_RE.findall(word.lower())}
        picked = [sense for sense in self.senses if given & set(sense.cues)]
        return picked[0] if len(picked) == 1 else None

    def hint(self) -> str:
        """One line naming the senses: for the models that plan and judge."""
        senses = "; ".join(f"{sense.meaning} ({', '.join(sense.marks[:3])})" for sense in self.senses)
        return f'"{self.word}" can mean: {senses}'


@lru_cache(maxsize=1)
def _listing() -> Dict[str, AmbiguousWord]:
    import yaml
    try:
        from yaml_to_llamaindex import ambiguous_words_db
    except (ImportError, OSError, yaml.YAMLError) as exc:
        log.warning("curated vocabulary not available (%s); no ambiguous words", exc)
        return {}
    listing: Dict[str, AmbiguousWord] = {}
    for word, entry in ambiguous_words_db.items():
        senses = tuple(
            Sense(name=str(name), meaning=str(sense.get("meaning") or name),
                  cues=tuple(str(cue).lower() for cue in sense.get("cues") or ()),
                  marks=tuple(str(mark).lower() for mark in sense.get("marks") or ()))
            for name, sense in (entry.get("senses") or {}).items())
        listed = tuple((str(code), str(sense)) for code, sense in (entry.get("listed_for") or {}).items())
        listing[str(word).lower()] = AmbiguousWord(str(word).lower(), senses, listed)
    return listing


def lookup(word: str) -> Optional[AmbiguousWord]:
    """The entry of *word* (case ignored); None when it has one sense."""
    return _listing().get((word or "").strip().lower())


def in_text(text: str) -> Tuple[AmbiguousWord, ...]:
    """The listed words that occur in *text*, in listing order."""
    words = set(_WORD_RE.findall((text or "").lower()))
    return tuple(entry for word, entry in _listing().items() if word in words)
