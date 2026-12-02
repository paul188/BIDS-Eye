"""
services/uncertain/text.py
------------------------------
Weaker forms of a text search, the 'probable' state of a text condition:
some of its words (relax_tsquery, relax_near), the words apart, and for a
paired term without senses its words apart or some of them (shorten_near). The result
is evidence.probable.ProbableWeakerSearchEvidence, which writes the SQL and the card text.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from senses import senses_of
from text_terms import MODIFIER_WORDS, NEVER_ALONE_WORDS

from services.evidence.base import UncertainEvidence
from services.evidence.probable import (
    ProbableWeakerSearchEvidence, ProbableWordsApartEvidence, TextSearch, WeakenedSearch, Weakening,
)
from services.fulltext.text_search import Clause
from services.fulltext.tsquery import (
    is_near, near_parts, query_words, split_top_level, without_labels,
)


# Words that qualify the thing searched for rather than name it, and nouns
# too general to stand for the term they were part of (backend/vocabulary/text_terms.py).
_MODIFIERS = MODIFIER_WORDS
_NEVER_ALONE = NEVER_ALONE_WORDS

# A shortened term that dropped a content word is evidence only when what is
# left is rare: at most this many datasets (about 1% of the 1,721) contain it.
# "consolidation" from "memory consolidation" (10) or "resective & surgery"
# (7) still stand for the term; "imagery" from "motor imagery" (42),
# "recognition" from "emotion recognition" (52) or "cortex" from "visual
# cortex" (142) do not (live database, 2026-11-17).
RELAXED_MAX_MATCHES = 17


def _says_nothing(part: str) -> bool:
    """A tsquery part that is only a modifier or a too-general noun."""
    bare = part.strip("()")
    return bare in _MODIFIERS or bare in _NEVER_ALONE


def _rare_enough(kept: List[str], guard: Optional[str]) -> bool:
    """Whether the shortened term matches few enough datasets to stand for the whole.

    True when the catalogue cannot be asked (no database): the shortening
    then stays as it was.
    """
    query = " & ".join(kept)
    from services.fulltext import word_frequencies
    # None when the catalogue cannot be asked (guarded_counts catches that).
    counts = word_frequencies.guarded_counts([query], [guard_for(query, guard)])
    if not counts:
        return True
    return counts[0] <= RELAXED_MAX_MATCHES


def guard_for(query: str, guard: Optional[str]) -> Optional[str]:
    """The part of *guard* that belongs to the words of *query*, without labels.

    A guard has one group per exact word, the asked word first:
    "(ageing | aging) & weight". A relaxed query that dropped a word drops
    its group, and searches the whole text, so the labels go.
    """
    if not guard:
        return None
    words = set(query_words(query))
    kept = []
    for group in split_top_level(without_labels(guard), "&"):
        asked = query_words(group)
        if asked and asked[0] in words:
            kept.append(group)
    return " & ".join(kept) or None


def _rarest_parts(parts: List[str], guard: Optional[str] = None) -> List[str]:
    """The rarer half of a term's parts (rounded up), in their original order.

    Rarity comes from how many datasets contain each part
    (word_frequencies.py); without it, the longest parts. A part
    with exact word forms (*guard*) is counted in those forms.
    """
    keep = (len(parts) + 1) // 2
    if keep >= len(parts):
        return parts
    from services.fulltext import word_frequencies
    # None when the catalogue cannot be asked (guarded_counts catches that).
    counts = word_frequencies.guarded_counts(parts, [guard_for(part, guard) for part in parts])
    if counts and len(counts) == len(parts):
        # A modifier ("young", "healthy", "many") is never kept in place of a
        # noun, however rare it happens to be.
        order = sorted(range(len(parts)),
                       key=lambda i: (_says_nothing(parts[i]), counts[i], -len(parts[i])))
    else:
        order = sorted(range(len(parts)), key=lambda i: -len(parts[i]))
    chosen = set(order[:keep])
    return [part for i, part in enumerate(parts) if i in chosen]


def relax_near(query: str) -> Optional[str]:
    """A 'near' search with its words anywhere instead of close together.

    "(social <1> conflict | … | conflict <2> social) | aggression"
    → "(social & conflict) | aggression". Never fewer words: the qualifier
    is what makes "social conflict" more than "conflict". None when the
    query has no word distances.
    """
    if not is_near(query):
        return None
    alternatives = []
    for alternative in split_top_level(query, "|"):
        if is_near(alternative):
            alternative = "(" + " & ".join(near_parts(alternative)) + ")"
        alternatives.append(alternative)
    return " | ".join(dict.fromkeys(alternatives))


def has_senses(query: str) -> bool:
    """True when a word of *query* has several meanings (backend/vocabulary/senses.yaml):
    its qualifier must stay ("social conflict"), so no word may be dropped."""
    return any(senses_of(word) for word in query_words(query))


def shorten_near(query: str, guard: Optional[str] = None) -> Optional[str]:
    """A 'near' search with words dropped, anywhere in the text: "brain tumor" → "tumor".

    For the words of one term that a question paired (backend/llm/preprocess/word_pairs.py),
    the same shortening as for words searched apart (relax_tsquery): the rarer
    half, and a content word only when few datasets have what is left. A
    pituitary adenoma dataset says "tumor" but never "brain". None when no
    word may be dropped, or when the query has no word distances.
    """
    if not is_near(query) or has_senses(query):
        return None
    alternatives, changed = [], False
    for alternative in split_top_level(query, "|"):
        if is_near(alternative):
            words = " & ".join(near_parts(alternative))
            shorter = relax_tsquery(words, guard)
            if shorter is not None and set(query_words(shorter)) < set(query_words(words)):
                alternative, changed = f"({shorter})" if "&" in shorter else shorter, True
            else:
                alternative = f"({words})"
        alternatives.append(alternative)
    return " | ".join(dict.fromkeys(alternatives)) if changed else None


def relax_tsquery(query: str, guard: Optional[str] = None) -> Optional[str]:
    """The weaker form of a tsquery: its rarer half, anywhere in the text.

    "young & children" → "children" ("young" is a modifier, never kept alone);
    "evaluated & resective & surgery" → "resective & surgery";
    "language:AB" → "language" (the README counts too);
    a 'near' search → all its words anywhere (relax_near).
    None when relaxing changes nothing.
    """
    near = relax_near(query)
    if near is not None:
        return near
    parts = [f"({p})" if ("|" in p and not p.startswith("(")) else p
             for p in split_top_level(without_labels(query), "&")]
    kept = _rarest_parts(parts, guard)
    # A word that says nothing alone ("state" from "resting & state",
    # "syndrome", "healthy") is no evidence: no weaker form then.
    if len(kept) < len(parts) and all(_says_nothing(k) for k in kept):
        return None
    # Dropping a content word ("visual & cortex" → "cortex") needs a rare
    # remainder; dropping only general words ("emotional & state" →
    # "emotional") does not. Otherwise every word stays and only the scope
    # widens.
    dropped = [p for p in parts if p not in kept]
    if dropped and not all(_says_nothing(p) for p in dropped) and not _rare_enough(kept, guard):
        kept = parts
    relaxed = " & ".join(kept)
    return relaxed if relaxed.replace(" ", "") != query.replace(" ", "") else None


def relax_text_condition(clause: Clause, alias: str) -> Optional[ProbableWeakerSearchEvidence]:
    """The weaker text evidence for the condition *clause* on the dataset row
    *alias*; None when no positive text search of it would change.

    Only the relaxed text searches of the condition count, any one of them:
    the rest of the condition (often an expensive check over the files) has
    already been evaluated for the confirmed state, and when it holds the
    dataset is confirmed anyway.
    """
    weakened: List[WeakenedSearch] = []
    searches = clause.find(stemmed=True)

    # A topic search excludes the meanings it does not want:
    #   phrase OR (alternatives AND NOT unwanted meanings).
    # Dropping that NOT is a weaker form too, so a dataset that matches an
    # alternative and also an unwanted meaning moves down instead of out.
    excluded_words = [w for s in searches if clause.negated(s) for w in query_words(s.query)]
    # In a topic condition (a 'near' search or such an exclusion) only the
    # first text search, the user's own phrase, has a weaker form of its
    # words. The alternatives that follow are what the phrase was widened
    # with; loosening them too ("interpersonal & conflict" anywhere) brought
    # back what the phrase was meant to exclude.
    topic = bool(excluded_words) or any(is_near(s.query) for s in searches)
    first = True
    for search in searches:
        if clause.negated(search) or search.column is None:   # None: never, for mypy
            continue
        query = search.query
        guard = search.guard.query if search.guard else None
        relaxed = relax_tsquery(query, guard) if (first or not topic) else None
        first = False
        words: Sequence[str]
        if relaxed is None:
            if not excluded_words:
                continue
            relaxed, weakening, words = query, Weakening.EXCLUDED_MEANING, excluded_words
        elif relax_near(query) is not None:
            weakening = Weakening.WORDS_APART
            words = [w for part in split_top_level(relaxed, "|") if "&" in part for w in query_words(part)]
        else:
            dropped = set(query_words(query)) - set(query_words(relaxed))
            if dropped:
                weakening, words = Weakening.WORDS_MISSING, sorted(dropped)
            else:
                # No word dropped: only the scope was widened, to the whole README.
                weakening, words = Weakening.README_ONLY, query_words(relaxed)
        forms: List[Tuple[str, Weakening, Sequence[str]]] = [(relaxed, weakening, words)]
        # The words of a paired term may also come with a word missing, like
        # any other search; not those of a topic, whose qualifier must stay.
        shorter = shorten_near(query, guard) if weakening == Weakening.WORDS_APART and not excluded_words else None
        if shorter is not None:
            missing = sorted(set(query_words(query)) - set(query_words(shorter)))
            forms.append((shorter, Weakening.WORDS_MISSING, missing))
        for relaxed, weakening, words in forms:
            # The word forms that were asked for stay with the words that are left.
            kept_guard = guard if relaxed == query else guard_for(relaxed, guard)
            weakened.append(WeakenedSearch(
                TextSearch(relaxed, kept_guard), search.column,
                search.guard.column if kept_guard and search.guard else None, weakening, tuple(words)))
    return ProbableWeakerSearchEvidence(tuple(weakened), alias=alias) if weakened else None


def text_evidence(clause: Clause, alias: str) -> Tuple[UncertainEvidence, ...]:
    """The weaker text evidence of *clause* as pieces, in the order they count:
    every word but apart (ProbableWordsApartEvidence, which uses up no
    unconfirmed condition), then the other weaker forms."""
    relaxed = relax_text_condition(clause, alias)
    if relaxed is None:
        return ()
    apart = tuple(s for s in relaxed.searches if s.weakening == Weakening.WORDS_APART)
    if not apart:
        return (relaxed,)
    rest = tuple(s for s in relaxed.searches if s.weakening != Weakening.WORDS_APART)
    pieces: List[UncertainEvidence] = [ProbableWordsApartEvidence(apart, alias=alias)]
    if rest:
        pieces.append(ProbableWeakerSearchEvidence(rest, alias=alias))
    return tuple(pieces)
