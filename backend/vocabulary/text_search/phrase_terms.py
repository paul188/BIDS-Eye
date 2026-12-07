"""
backend/vocabulary/text_search/phrase_terms.py
----------------------------------
The multi-word terms of lists/phrase_terms.yaml, as sequences of the parts
text_terms.split_words() makes ("theory of mind" → ("theory", "of", "mind")).

text_terms.split_words() joins a listed phrase into one word, so its parts
must stand adjacent wherever the term is searched; breaks_a_phrase() keeps a
vocabulary label from matching one word of a closed phrase (one whose words
mean something else alone) or its words reordered.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import FrozenSet, List, Sequence, Tuple

import yaml
from vocabulary.text_search.text_fold import fold
from vocabulary.vocabulary_lists import LISTS_DIR

_PATH = LISTS_DIR / "phrase_terms.yaml"
_PART_RE = re.compile(r"[a-z0-9]+")


def parts(phrase: str) -> Tuple[str, ...]:
    """The alphanumeric parts of *phrase*, folded as split_words() folds them."""
    return tuple(_PART_RE.findall(fold(phrase)))


def read(key: str = "terms") -> FrozenSet[Tuple[str, ...]]:
    """The phrases under *key* of the list file as their parts; phrases of
    one part are left out."""
    raw = yaml.safe_load(_PATH.read_text(encoding="utf-8")) or {}
    return frozenset(p for p in (parts(str(t)) for t in raw.get(key) or []) if len(p) > 1)


@lru_cache(maxsize=1)
def listed() -> FrozenSet[Tuple[str, ...]]:
    """read(), once per process."""
    return read()


@lru_cache(maxsize=1)
def closed() -> FrozenSet[Tuple[str, ...]]:
    """The listed phrases whose words mean something else alone ("phase
    encoding", "hearing loss"), once per process."""
    return read("closed") & listed()


@lru_cache(maxsize=1)
def longest() -> int:
    """The most parts a listed phrase has (0 without phrases)."""
    return max((len(p) for p in listed()), default=0)


def _closed_places(words: Sequence[str]) -> List[Tuple[int, int]]:
    """Every place a closed phrase stands in *words*, as (start, end); nested
    and overlapping ones included."""
    shut = closed()
    sizes = {len(p) for p in shut}
    return [(i, i + n) for n in sizes for i in range(len(words) - n + 1)
            if tuple(words[i:i + n]) in shut]


def cuts_a_phrase(term: str, inner: str) -> bool:
    """True when *inner* stands in *term* only as a piece of a closed phrase:
    "encoding" in "opposite phase encoding" (it is not the memory encoding).
    A piece that is itself a listed phrase ("phase encoding") is not cut, and
    an open phrase may be cut: "eeg" in "sleep eeg" is still EEG."""
    words, piece = parts(term), parts(inner)
    size = len(piece)
    if not size or size >= len(words):
        return False
    places = [i for i in range(len(words) - size + 1) if words[i:i + size] == piece]
    shut = _closed_places(words)
    whole = piece in listed()

    def cut(i: int) -> bool:
        for start, end in shut:
            if not (start < i + size and i < end) or (i <= start and end <= i + size):
                continue
            if whole and start <= i and i + size <= end:
                continue
            return True
        return False

    return bool(places) and all(cut(i) for i in places)


def reorders_a_phrase(term: str, label: str) -> bool:
    """True when *label* holds a closed phrase of *term* with its words in
    another order: "encoding phase" (a memory task) for "phase encoding"."""
    words, other = parts(term), parts(label)
    for start, end in _closed_places(words):
        phrase = words[start:end]
        size = len(phrase)
        for i in range(len(other) - size + 1):
            window = other[i:i + size]
            if window != phrase and sorted(window) == sorted(phrase):
                return True
    return False


def breaks_a_phrase(term: str, label: str) -> bool:
    """True when matching *label* to *term* would take a closed phrase of the
    term apart: cuts_a_phrase() or reorders_a_phrase()."""
    return cuts_a_phrase(term, label) or reorders_a_phrase(term, label)
