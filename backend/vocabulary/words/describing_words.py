"""Words that describe the participants, not what to search: "in humans", "in vivo".

A describing word (describing_words.yaml) is never searched. "human" asks
for a species, which the species filter answers; "in vivo" and "alive" are
true of every dataset. Required as text, they dropped the datasets whose text
does not happen to use them (live, 2026-12-03: "spinal cord in humans"
found 7 of 31 spinal cord datasets).

    strip_describing("spine in humans")                -> Stripped("spine", human=True)
    strip_describing("Cervical cord MRI in-vivo")      -> Stripped("Cervical cord MRI")
    strip_describing("spinal cord in in-vivo humans")  -> Stripped("spinal cord", human=True)
    strip_describing("event-related potentials")       -> Stripped("event-related potentials")
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import yaml

from vocabulary.vocabulary_lists import LISTS_DIR

log = logging.getLogger(__name__)

_WORDS_PATH = LISTS_DIR / "describing_words.yaml"
_PUNCT = ".,;:()'\"!?"


@dataclass(frozen=True)
class _Words:
    human: Tuple[Tuple[str, ...], ...]
    everywhere: Tuple[Tuple[str, ...], ...]
    dangling: frozenset
    healthy: frozenset = frozenset()
    healthy_kept_in_text: frozenset = frozenset()
    people: frozenset = frozenset()
    participant_line_words: frozenset = frozenset()


def _phrases(values: Optional[Sequence[str]]) -> Tuple[Tuple[str, ...], ...]:
    # Longest first, so "in humans" wins over "humans".
    out = {tuple(str(v).lower().split()) for v in values or () if str(v).strip()}
    return tuple(sorted(out, key=len, reverse=True))


def _words(values: Optional[Sequence[str]]) -> frozenset:
    return frozenset(str(w).lower() for w in values or ())


@lru_cache(maxsize=1)
def words() -> _Words:
    """The word lists of describing_words.yaml. Without the file nothing is a describing word."""
    try:
        data = yaml.safe_load(_WORDS_PATH.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        log.warning("describing words not read from %s (%s): 'in vivo' is searched as words",
                    _WORDS_PATH, exc)
        data = {}
    return _Words(
        human=_phrases(data.get("human")),
        everywhere=_phrases(data.get("everywhere")),
        dangling=_words(data.get("dangling")),
        healthy=_words(data.get("healthy")),
        healthy_kept_in_text=_words(data.get("healthy_kept_in_text")),
        people=_words(data.get("people")),
        participant_line_words=_words(data.get("participant_line_words")),
    )


@dataclass(frozen=True)
class Stripped:
    """A term without its describing words.

    text:     what is left to search ("" when nothing is)
    human:    the term limited the participants to humans
    removed:  the describing words taken out, as written
    """
    text: str
    human: bool = False
    removed: Tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.removed)


def _bare(token: str) -> str:
    return token.lower().strip(_PUNCT)


def _match(bare: Sequence[str], at: int, phrases: Sequence[Tuple[str, ...]]) -> int:
    for phrase in phrases:
        if tuple(bare[at:at + len(phrase)]) == phrase:
            return len(phrase)
    return 0


def strip_describing(term: str) -> Stripped:
    """*term* without its describing words; unchanged when it holds none."""
    tokens = (term or "").split()
    bare = [_bare(t) for t in tokens]
    w = words()
    kept: List[str] = []
    removed: List[str] = []
    human = False
    i = 0
    while i < len(tokens):
        n = _match(bare, i, w.human)
        if n:
            human = True
        else:
            n = _match(bare, i, w.everywhere)
        if n:
            removed.append(" ".join(tokens[i:i + n]))
            # At the end of the term a joining word before it joins nothing: "spine in [humans]".
            while i + n >= len(tokens) and kept and _bare(kept[-1]) in w.dangling:
                kept.pop()
            i += n
            continue
        kept.append(tokens[i])
        i += 1
    if not removed:
        return Stripped(term)
    while kept and _bare(kept[-1]) in w.dangling:
        kept.pop()
    while kept and _bare(kept[0]) in w.dangling:
        kept.pop(0)
    text = " ".join(kept).strip(" ,;")
    return Stripped(text, human=human, removed=tuple(removed))
