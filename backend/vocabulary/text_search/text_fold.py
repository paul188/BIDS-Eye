"""
backend/vocabulary/text_search/text_fold.py
-------------------------------
The one character folding for text that is matched: a question's words and
the stored text they are compared with go through the same function.

    fold("Sjögren’s Syndrome")  → "sjogren syndrome"
    fold("O'Neill")             → "o neill"
    fold("Straße")              → "strasse"

Why one function: a query word and a document word only match if both were
normalised the same way. Manning, Raghavan & Schütze, *Introduction to
Information Retrieval* (Cambridge UP, 2008), §2.2.1, p. 24: "you always want
to do the exact same tokenization of document and query words". Free online
edition: https://nlp.stanford.edu/IR-book/

The rules follow PostgreSQL's parser, which splits words at an apostrophe
("O'Neill" → o, neill), so that a question folded here meets the stored
vectors (services/fulltext/vectors.py) word for word. Expanding a word into
other words (spellings, synonyms) is a separate, question-side step on top of
this (§2.2.3); it never replaces the folding.

Not for text that must stay exact: the key of a stored question
(services/stores/saved_sql.normalize) and ids built from names.
"""

from __future__ import annotations

import re
import unicodedata

# Letters without a decomposition that unaccent still maps to plain ones.
_PLAIN_LETTERS = str.maketrans({"ø": "o", "æ": "ae", "œ": "oe", "ł": "l", "đ": "d",
                                "ð": "d", "þ": "th", "ı": "i"})
_APOSTROPHES = "'’‘`´ʼ"
# "Parkinson's" → "parkinson", "patients'" → "patients".
_POSSESSIVE_RE = re.compile(rf"(?<=\w)[{_APOSTROPHES}]s\b|(?<=s)[{_APOSTROPHES}](?!\w)")
_APOSTROPHE_RE = re.compile(rf"[{_APOSTROPHES}]")


def fold(text: str) -> str:
    """Lower case, accents off, ligatures and ß spelled out, possessives
    dropped, other apostrophes splitting words."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    text = _POSSESSIVE_RE.sub("", text.translate(_PLAIN_LETTERS))
    return _APOSTROPHE_RE.sub(" ", text)
