"""
services/sources/dataset_text.py
--------------------------------
The text a dataset's authors wrote: its title, description and README. A
search names the parts it reads (Part); all three by default.

Each search asks the index (search_index.py) for the candidates first, then
reads the text itself: the index also holds labels and the LLM-written
profile, which the authors did not write.
"""

from __future__ import annotations

from enum import Enum
from typing import Sequence

from sql_text import sql_string

from services.fulltext.vectors import TS_CONFIG
from services.schema.tables import datasets
from services.sources import search_index


class Part(Enum):
    """A part of the dataset's text, by its column."""
    TITLE = datasets.c.name.name
    DESCRIPTION = datasets.c.description_text.name
    README = datasets.c.readme_text.name


ALL_PARTS = (Part.TITLE, Part.DESCRIPTION, Part.README)

# Characters that are part of a word, in Postgres regex classes.
_WORD_CHARS = "[:alnum:]_"


def text(alias: str, parts: Sequence[Part] = ALL_PARTS) -> str:
    """SQL: the *parts* of the dataset's text as one string."""
    return "(" + " || ' ' || ".join(f"COALESCE({alias}.{part.value}, '')" for part in parts) + ")"


def has_words(alias: str, query: str, parts: Sequence[Part] = ALL_PARTS) -> str:
    """SQL: the *parts* match the tsquery *query*. "/" counts as a space, as in
    the index."""
    tsquery = f"TO_TSQUERY('{TS_CONFIG}', {sql_string(query)})"
    return (f"({search_index.matches(alias, query)} "
            f"AND TO_TSVECTOR('{TS_CONFIG}', TRANSLATE({text(alias, parts)}, '/', ' ')) @@ {tsquery})")


def matches_pattern(alias: str, pattern: str, indexed_words: str, *, ignore_case: bool = False,
                    whole_words: bool = False, not_before: str = "",
                    parts: Sequence[Part] = ALL_PARTS) -> str:
    """SQL: the *parts* match the Postgres regex *pattern*.

    *indexed_words*: a tsquery that every matching text matches too; the
    index finds the candidates with it, so the regex reads only those.
    *whole_words*: the pattern starts and ends at a word boundary, and no
    character of *not_before* follows it.
    """
    if whole_words:
        pattern = f"(^|[^{_WORD_CHARS}])" + pattern + f"($|[^{_WORD_CHARS}{not_before}])"
    operator = "~*" if ignore_case else "~"
    return (f"({search_index.matches(alias, indexed_words)} "
            f"AND {text(alias, parts)} {operator} {sql_string(pattern)})")
