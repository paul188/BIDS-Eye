"""
backend/llm/preprocess/word_pairs.py
------------------------------------
Which words of a searched phrase belong together.

"auditory hallucinations" was searched as two words anywhere in a dataset's
text: an auditory task whose README rules out "a history of hallucinations"
matched. A dataset that means the term writes its words next to each other
in 91% of cases (benchmarks/phrases/results/2026-11-20_term_grammar_in_papers.md);
words anywhere in the whole text add about 65% false matches. So the words
of one term are searched close together ('near', backend/vocabulary/text_terms.py),
and the other words stay "anywhere".

Two signals decide what one term is:

  - a multi-word term the vocabulary lists (diagnoses, tasks, cognitive
    constructs: "sleep deprivation", "working memory"), longest first;
  - an adjective and the noun right after it ("auditory hallucinations",
    "emotional faces"), or the listed term right after it ("visual working
    memory"). Of a run of adjectives only the last binds ("healthy older
    adults" → "older adults" and "healthy").

Two nouns side by side are only a term when the vocabulary lists them:
"prism adaptation" is one, "hallucinations schizophrenia" is two. A grammar
model cannot tell these apart in a keyword query; spaCy's parser tied both
together (2026-12-02), while its part-of-speech tags for adjectives were right.

The part-of-speech tags come from spaCy (en_core_web_sm, tagger only, about
3 ms per phrase). Without spaCy or its model only the vocabulary decides.
Whether a pair is also written close together in the catalogue is checked
by the caller (backend/llm/preprocess/augment.py), which knows the database.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, List, Optional, Sequence, Tuple

import reference_vocabulary as _reference_vocabulary
from retriever import is_listed as _is_listed

log = logging.getLogger(__name__)

SPACY_MODEL = "en_core_web_sm"

# The longest term searched as one: a 'near' term of more words needs only
# all of its words (backend/services/fulltext/tsquery.py NEAR_MAX_WORDS).
MAX_TERM_WORDS = 4

_NOUNS = frozenset(("NOUN", "PROPN"))
_ADJECTIVE = "ADJ"

# Adjectives that say how much or which, not what: "many subjects",
# "other tasks", "new data" are not terms.
_NOT_TERM_ADJECTIVES = frozenset("""
many more most several various different other same new recent available public open
free whole entire specific certain such similar additional multiple numerous few
large small big huge complete full good ideal suitable preferred
""".split())

# Endings of adjectives the tagger reads as nouns without a sentence around
# them: "structural functional" gave functional/NOUN. Such a word counts as an
# adjective when "it is <word>" also tags it so ("empathy" does too, but has
# no such ending).
_ADJECTIVE_ENDING = re.compile(r"(?:al|ic|ive|ous|ary|ful|less|able|ible|ar)$")

# Vocabulary fields whose multi-word entries are terms.
_LISTED_FIELDS = ("diagnosis", "task", "cognitive_construct")
_REFERENCE_FIELDS = ("diagnosis", "task")


@dataclass(frozen=True)
class WordGroup:
    """Words of a phrase; *together* when they form one term."""
    text: str
    together: bool
    start: int


@lru_cache(maxsize=1)
def _tagger() -> Optional[Any]:
    """spaCy with the part-of-speech tagger only; None when not installed."""
    try:
        import spacy
        return spacy.load(SPACY_MODEL, exclude=["parser", "ner", "lemmatizer", "senter"])
    except (ImportError, OSError) as exc:
        log.warning("spaCy model %s not available (%s): word pairs from the vocabulary only",
                    SPACY_MODEL, exc)
        return None


def load_tagger() -> bool:
    """Load the tagger now (app startup); False when spaCy or its model is missing."""
    return _tagger() is not None


def _tags(words: Sequence[str]) -> Optional[List[str]]:
    """The part of speech of each word, the words as given (no re-tokenising)."""
    nlp = _tagger()
    if nlp is None:
        return None
    from spacy.tokens import Doc
    doc = nlp(Doc(nlp.vocab, words=list(words)))
    tags = [token.pos_ for token in doc]
    for i, word in enumerate(words):
        if tags[i] in _NOUNS and _ADJECTIVE_ENDING.search(_bare(word)) \
                and nlp(f"it is {_bare(word)}")[-1].pos_ == _ADJECTIVE:
            tags[i] = _ADJECTIVE
    return tags


def _bare(word: str) -> str:
    return word.lower().strip(".,;:()'\"")


def is_listed_term(words: Sequence[str]) -> bool:
    """True when the vocabulary lists *words* as one term."""
    term = " ".join(_bare(w) for w in words)
    return (any(_is_listed(field, term) for field in _LISTED_FIELDS)
            or any(_reference_vocabulary.knows(field, term) for field in _REFERENCE_FIELDS))


def _listed_spans(words: Sequence[str]) -> List[Tuple[int, int]]:
    """(start, end) of the listed terms of two or more words, longest first, left to right."""
    spans: List[Tuple[int, int]] = []
    i = 0
    while i < len(words):
        for size in range(min(MAX_TERM_WORDS, len(words) - i), 1, -1):
            if is_listed_term(words[i:i + size]):
                spans.append((i, i + size))
                i += size
                break
        else:
            i += 1
    return spans


def _adjective_spans(words: Sequence[str], tags: Sequence[str],
                     listed: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """The adjective right before a noun or listed term, joined to it; *listed* spans may grow.

    Only the last adjective of a run binds: "structural functional
    connectivity" is mostly written "structural and functional connectivity"
    or "structural connectivity and functional connectivity", so
    "functional connectivity" is the term and "structural" a word of its own.
    """
    starts = dict(listed)
    covered = {i for start, end in listed for i in range(start, end)}
    spans: List[Tuple[int, int]] = []
    for i in range(len(words) - 1):
        nxt = i + 1
        if i in covered or tags[i] != _ADJECTIVE or _bare(words[i]) in _NOT_TERM_ADJECTIVES:
            continue
        if nxt in starts:
            end = starts[nxt]
            if end - i <= MAX_TERM_WORDS:
                listed.remove((nxt, end))
                spans.append((i, end))
                covered.update(range(i, end))
        elif nxt not in covered and tags[nxt] in _NOUNS:
            spans.append((i, nxt + 1))
            covered.update((i, nxt))
    return spans


def word_groups(text: str) -> List[WordGroup]:
    """The terms of *text* and its other words, in the order of their first word.

    "auditory hallucinations schizophrenia" → [auditory hallucinations (together),
    schizophrenia]; "EEG memory" → [EEG memory] (no term: all words apart).
    """
    words = text.split()
    if len(words) < 2:
        return [WordGroup(text.strip(), False, 0)] if words else []
    spans = _listed_spans(words)
    tags = _tags(words)
    if tags is not None:
        spans = spans + _adjective_spans(words, tags, spans)
    spans.sort()
    groups = [WordGroup(" ".join(words[s:e]), True, s) for s, e in spans]
    covered = {i for s, e in spans for i in range(s, e)}
    rest = [i for i in range(len(words)) if i not in covered]
    if rest:
        groups.append(WordGroup(" ".join(words[i] for i in rest), False, rest[0]))
    return sorted(groups, key=lambda g: g.start)
