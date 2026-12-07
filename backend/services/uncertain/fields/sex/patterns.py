"""
services/uncertain/fields/sex/patterns.py
---------------------------------------------
How a dataset's text names participants of one sex: the words (from the
vocabulary), the regex that finds them said of participants, and the
indexed words that prefilter it.
"""

from __future__ import annotations

from typing import Tuple

from vocabulary.concepts import text_evidence  # backend/vocabulary/ is on the path wherever the backend runs


def text_words(sex: str) -> Tuple[str, ...]:
    """The words a dataset's text uses for participants of *sex*.

    From the vocabulary (text_words of the sex entries in
    backend/vocabulary/lists/value_mappings.yaml): every common English word, none left out by
    hand. Whether a mention is about the participants is decided by its
    grammar (_PARTICIPANT_RE), the same for every word: "22 women" counts;
    generic "man" without a count ("the brain of man", "Isle of Man") and a
    possessive ("a woman's voice") do not. Not measured against recorded sex
    yet.
    """
    return text_evidence.text_words("sex").get(sex, ())


# A sex word said of participants: after a count ("22 women", "12 healthy
# young men", "a 34-year-old woman"), before one ("females: 12", "women
# (n = 14)"), or with a word for the people studied ("female participants",
# "subjects were male").
_PARTICIPANT_RE = (r"([0-9]+[ -]([a-z-]+ ){{0,3}}({w})|({w})[ :=(]+(n ?= ?)?[0-9]+"
                   r"|({w}) ({people})|({people}) (were|are) (all )?({w}))")
# "Only female participants": "only" and "all" are english stopwords, so a
# tsquery cannot say it; a regex over the dataset's own text does.
_ONLY_SEX_RE = (r"(all[- ]?({w})|({w})[- ]only|only ({w})|exclusively ({w})"
                r"|all (participants|subjects|volunteers) (were|are) ({w}))")


def participants_regex(sex: str, only: bool) -> str:
    """Where a text names participants of *sex*; with *only*, where it says
    all of them are."""
    words = "|".join(text_words(sex))
    only_pattern = _ONLY_SEX_RE.format(w=words)
    if only:
        return only_pattern
    # "An all-female sample" names female participants too.
    people = "|".join(text_evidence.people_words())
    return f"({_PARTICIPANT_RE.format(w=words, people=people)}|{only_pattern})"


def sex_tsquery(sex: str) -> str:
    """Indexed words that the texts matching the regexes have. A prefilter
    only: the regex decides. It misses a word glued to the next sentence
    ("22 females.The", one token in the index); none of the 112 female and
    77 male matches on the live database (2026-11-25) did."""
    words = text_words(sex)
    # "allfemale" is one word in the index.
    return " | ".join((*words, *(f"all{word}" for word in words)))
