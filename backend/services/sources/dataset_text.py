"""
services/sources/dataset_text.py
--------------------------------
The text a dataset's authors wrote: its title, description and README. A
search names the parts it reads (Part); all three by default.

    dataset_text.mentions(["infant", "toddler"])                       the words, stemmed
    dataset_text.mentions(["women"], how=Match.WHOLE_WORDS)            as written, any case
    dataset_text.matches_pattern(r"7 ?T(esla)?", indexed_words="7t")   a regex of one's own

Each returns a condition (a sqlglot expression) on the dataset row *alias*:
combine conditions with & | ~, render them with query.sql(), or run one
alone with query.datasets(). Each asks the index (search_index.py) for the
candidates first, then reads the text itself: the index also holds labels
and the LLM-written profile, which the authors did not write.

The string functions at the end (start, present, headline, length) are
parts of job queries written as text: the README snippets, the re-ranker,
the indexing batch.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import List, Sequence

from sqlglot import exp

from services.fulltext.vectors import TEXT_CONFIG
from services.schema.tables import datasets
from services.sources import search_index


class Part(Enum):
    """A part of the dataset's text, by its column."""
    TITLE = datasets.c.name.name
    DESCRIPTION = datasets.c.description_text.name
    README = datasets.c.readme_text.name


ALL_PARTS = (Part.TITLE, Part.DESCRIPTION, Part.README)


class Match(Enum):
    """How mentions() looks for its words."""
    WORDS = "words"              # stemmed, as the full-text search does: "infants" finds "infant"
    WHOLE_WORDS = "whole_words"  # as written, any case, not inside another word


# Characters that are part of a word, in Postgres regex classes.
_WORD_CHARS = "[:alnum:]_"


# ── Conditions ────────────────────────────────────────────────────────────────

def text_of(parts: Sequence[Part] = ALL_PARTS, *, alias: str = "d") -> exp.Expression:
    """The *parts* of the dataset's text as one string, separated by spaces."""
    pieces: List[exp.Expression] = []
    for part in parts:
        if pieces:
            pieces.append(exp.Literal.string(" "))
        pieces.append(exp.Coalesce(this=exp.column(part.value, table=alias),
                                   expressions=[exp.Literal.string("")]))
    joined = pieces[0]
    for piece in pieces[1:]:
        joined = exp.DPipe(this=joined, expression=piece, safe=True)
    return exp.Paren(this=joined)


def has_words(query_text: str, parts: Sequence[Part] = ALL_PARTS, *, alias: str = "d") -> exp.Condition:
    """The *parts* match the tsquery *query_text*. "/" counts as a space, and
    accents do not count, as in the index."""
    vector = exp.Anonymous(this="TO_TSVECTOR", expressions=[
        exp.Literal.string(TEXT_CONFIG),
        exp.Translate(this=text_of(parts, alias=alias), from_=exp.Literal.string("/"),
                      to=exp.Literal.string(" "))])
    in_text = exp.MatchAgainst(this=search_index.tsquery_call(exp.Literal.string(query_text)),
                               expressions=[vector])
    return exp.Paren(this=exp.and_(search_index.match(query_text, alias=alias), in_text))


def matches_pattern(pattern: str, indexed_words: str, *, ignore_case: bool = False,
                    whole_words: bool = False, not_before: str = "",
                    parts: Sequence[Part] = ALL_PARTS, alias: str = "d") -> exp.Condition:
    """The *parts* match the Postgres regex *pattern*.

    *indexed_words*: a tsquery that every matching text matches too; the
    index finds the candidates with it, so the regex reads only those.
    *whole_words*: the pattern starts and ends at a word boundary, and no
    character of *not_before* follows it.
    """
    if whole_words:
        pattern = f"(^|[^{_WORD_CHARS}])" + pattern + f"($|[^{_WORD_CHARS}{not_before}])"
    regex = exp.RegexpILike if ignore_case else exp.RegexpLike
    in_text = regex(this=text_of(parts, alias=alias), expression=exp.Literal.string(pattern))
    return exp.Paren(this=exp.and_(search_index.match(indexed_words, alias=alias), in_text))


def mentions(words: Sequence[str], parts: Sequence[Part] = ALL_PARTS, how: Match = Match.WORDS, *,
             alias: str = "d") -> exp.Condition:
    """The *parts* name one of *words* ("older-adults" or "older adults": the
    pieces next to each other)."""
    if not words:
        raise ValueError("mentions() needs at least one word")
    if how is Match.WORDS:
        return has_words(words_tsquery(words), parts, alias=alias)
    pattern = "(" + "|".join("[ -]".join(re.escape(piece) for piece in _pieces(word))
                             for word in words) + ")"
    return matches_pattern(pattern, words_tsquery(words), ignore_case=True, whole_words=True,
                           parts=parts, alias=alias)


def words_tsquery(words: Sequence[str]) -> str:
    """A tsquery for any of *words*; a word of several pieces is a phrase."""
    phrases = []
    for word in words:
        pieces = _pieces(word)
        phrases.append("(" + " <-> ".join(pieces) + ")" if len(pieces) > 1 else pieces[0])
    return " | ".join(phrases)


def _pieces(word: str) -> List[str]:
    return [piece for piece in re.split(r"[ -]+", word) if piece]


# ── Parts of job queries, as text ─────────────────────────────────────────────

def start(alias: str, part: Part, chars: str) -> str:
    """SQL: the first *chars* characters of *part* (a number or a bind parameter)."""
    return f"left({alias}.{part.value}, {chars})"


def present(alias: str, part: Part) -> str:
    """SQL: the dataset has *part*, and it is not empty."""
    return f"{alias}.{part.value} IS NOT NULL AND {alias}.{part.value} <> ''"


def headline(alias: str, part: Part, tsquery_sql: str, chars: str, options: str,
             config: str = TEXT_CONFIG) -> str:
    """SQL: ts_headline of the first *chars* characters of *part*: the passage
    where *tsquery_sql* matches, its words marked as *options* say. *config*
    reads the text: TEXT_CONFIG, or EXACT_TEXT_CONFIG for a query on the
    unstemmed vector."""
    return f"ts_headline('{config}', {start(alias, part, chars)}, {tsquery_sql}, {options})"


def length(alias: str, parts: Sequence[Part]) -> str:
    """SQL: how many characters the *parts* have together; 0 for none."""
    return " + ".join(f"length(coalesce({alias}.{part.value}, ''))" for part in parts)
