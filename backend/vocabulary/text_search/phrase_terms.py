"""
backend/vocabulary/text_search/phrase_terms.py
----------------------------------
The multi-word terms of lists/phrase_terms.yaml, as sequences of the parts
text_terms.split_words() makes ("theory of mind" → ("theory", "of", "mind")).

text_terms.split_words() joins a listed phrase into one word, so its parts
must stand adjacent wherever the term is searched.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import FrozenSet, Tuple

import yaml
from vocabulary.text_search.text_fold import fold
from vocabulary.vocabulary_lists import LISTS_DIR

_PATH = LISTS_DIR / "phrase_terms.yaml"
_PART_RE = re.compile(r"[a-z0-9]+")


def parts(phrase: str) -> Tuple[str, ...]:
    """The alphanumeric parts of *phrase*, folded as split_words() folds them."""
    return tuple(_PART_RE.findall(fold(phrase)))


def read() -> FrozenSet[Tuple[str, ...]]:
    """Every phrase of the list file as its parts; phrases of one part are left out."""
    raw = yaml.safe_load(_PATH.read_text(encoding="utf-8")) or {}
    return frozenset(p for p in (parts(str(t)) for t in raw.get("terms") or []) if len(p) > 1)


@lru_cache(maxsize=1)
def listed() -> FrozenSet[Tuple[str, ...]]:
    """read(), once per process."""
    return read()


@lru_cache(maxsize=1)
def longest() -> int:
    """The most parts a listed phrase has (0 without phrases)."""
    return max((len(p) for p in listed()), default=0)
