"""
search_pipeline/rerank/asked_question.py
----------------------------------------
The question as the re-ranker's judge reads it: a misspelt word replaced by
the word the search was made with.

The search reads "resting state stoke" as stroke. The judge got the question
as typed, next to conditions that say "stroke", and kept the same eight weak
results it rejected for "resting state stroke" (live log, 2026-12-14).
"""

from __future__ import annotations

import re
from typing import Iterable, List, Set

from rapidfuzz.distance import OSA

_WORD_RE = re.compile(r"[^\W\d_]+")
# Shorter words are one letter from too many others ("fear" / "year").
MIN_LETTERS = 5


def _is_misspelling(typed: str, searched: str) -> bool:
    """One letter added, left out, changed or swapped; not the first one
    ("mouse" / "house"), and not only a plural s."""
    return (len(searched) >= MIN_LETTERS and typed[0] == searched[0]
            and typed != searched + "s" and searched != typed + "s"
            and OSA.distance(typed, searched, score_cutoff=1) == 1)


def with_searched_spelling(question: str, searched: Iterable[str]) -> str:
    """*question* with each word the search does not use, but has exactly one
    near spelling of, written as the search writes it. *searched*: the texts
    and tsquery words of the search."""
    known: Set[str] = {word.lower() for part in searched for word in _WORD_RE.findall(part)}

    def spelled(match: re.Match) -> str:
        word = match.group(0)
        typed = word.lower()
        if len(typed) < MIN_LETTERS or typed in known:
            return word
        near: List[str] = [k for k in known if _is_misspelling(typed, k)]
        return near[0] if len(near) == 1 else word

    return _WORD_RE.sub(spelled, question)
