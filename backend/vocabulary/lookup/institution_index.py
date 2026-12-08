"""
backend/vocabulary/lookup/institution_index.py
------------------------
Resolve an institution named in a user question ("Stanford", "MIT",
"Beijing Normal University") to the exact strings stored in
bids_datasets.institutions.

The stored names come from the InstitutionName field of DICOM headers, so the
same site appears in many spellings ('NIH_FMRIF', 'NIH FMRIF',
'Beijing Normal Universtiy/2773C4/'), and names are short codes as often as
full names. This is a string-matching problem, not a semantic one: an
embedding would place 'University of Washington' next to 'Washington
University' (two different institutions) and 'MIT' nowhere near 'McGovern
Institute'. Matching works on normalised word tokens instead:

  1. Normalise both sides: fold accents and German umlaut spellings
     ('Universitaet' = 'Universität' = 'Universitat'), lower-case, split on
     anything that is not a letter or digit, rejoin possessives ('Queen s')
     and split prefixes ('Mc Gill'). The crawler matches the stored names to
     the Research Organization Registry with the same normalize()
     (ingest/openneuro-crawler/remote/site_places.py).
  2. Expand the user term with a small curated alias table
     (MIT ↔ Massachusetts Institute of Technology ↔ McGovern Institute).
  3. Phrase match: the term's tokens must occur as consecutive whole tokens
     of a stored name, in order. Whole tokens keep 'MIT' from matching
     'Brains Unlimited'; order keeps 'Washington University' apart from
     'University of Washington'. Tokens of six or more letters may differ by
     one edit, which absorbs typos in the stored data ('Universtiy',
     'Nortwestern').
  4. Only if no phrase matches: every distinctive token of the term
     (generic words such as 'university' or 'institute' removed) must occur
     in the name, in any order. 'Oxford University' then finds
     'University of Oxford'.

The resolved strings become an exact array filter
(d.institutions && ARRAY[...]) that the GIN index on the column serves; see
backend/llm/preprocess/. Terms that resolve to nothing fall back to
full-text search via text_alternatives().

The backend reads the names from the database and hands them to set_names()
at startup and again when they changed
(backend/services/database_stats/database_stats.py). Until then, and outside
the backend, backend/vocabulary/name_index.json is the source.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml
from rapidfuzz.distance import OSA

from vocabulary.text_search.text_fold import fold
from vocabulary.vocabulary_lists import LISTS_DIR

log = logging.getLogger(__name__)

Tokens = Tuple[str, ...]

# A term that matches more stored names than this is too vague to be useful
# as a filter (it would mostly match by accident).
MAX_NAMES_PER_TERM = 60

# Tokens this long may differ by one edit (insertion, deletion, substitution
# or transposition of adjacent letters).
_MIN_FUZZY_TOKEN = 6

# Text fallback: phrases this short are left out, because full-text search
# cannot tell the acronym from an ordinary word ('MIT' is German for 'with').
_MIN_TEXT_PHRASE = 4

SCORE_PHRASE = 1.0
SCORE_PHRASE_FUZZY = 0.9
ALIAS_FACTOR = 0.95
SCORE_TOKENS = 0.8

# The words and names of lists/institutions.yaml.
with (LISTS_DIR / "institutions.yaml").open(encoding="utf-8") as _handle:
    _LISTED = yaml.safe_load(_handle)

_UMLAUT_SPELLINGS = tuple((str(spelled), str(plain)) for spelled, plain in _LISTED["spelling_folds"].items())
# Dropped on both sides ("Max Planck Institute in Leipzig").
_PLACE_CONNECTORS = frozenset(str(w) for w in _LISTED["place_connectors"])
# Words that say what kind of place it is, not which one.
_GENERIC_TOKENS = frozenset(str(w) for w in _LISTED["generic_words"])
# Each group is one institution under several names.
_ALIAS_GROUPS: Sequence[Sequence[str]] = tuple(tuple(str(n) for n in group)
                                               for group in _LISTED["same_institution"])
# One-way: a parent name → the names of its hospitals and centres.
_UMBRELLAS: Dict[str, Sequence[str]] = {
    str(parent): tuple(str(m) for m in umbrella["members"])
    for umbrella in _LISTED["umbrellas"] for parent in umbrella["parents"]
}


# ── Normalisation ─────────────────────────────────────────────────────────────

def _fold_token(token: str) -> str:
    for spelled, plain in _UMLAUT_SPELLINGS:
        token = token.replace(spelled, plain)
    return token


def tokens(text: str) -> Tokens:
    """Normalised word tokens of an institution name or a user term.

    'Max-Planck-Institut für Kognitions_ und Neurowissenschaften'
        → ('max', 'planck', 'institut', 'fur', 'kognitions', 'und', 'neurowissenschaften')
    """
    # In a name the 's is part of it: Queen's = Queens (fold() would drop it).
    # A split prefix joins its name: 'Mc Gill' = 'McGill' (scanner headers).
    text = re.sub(r"\bMc[\s_]+(?=[A-Z])", "Mc", re.sub(r"['’`]s\b", "s", text or ""))
    raw = re.findall(r"[a-z0-9]+", fold(text))
    merged: List[str] = []
    for token in raw:
        if token == "s" and merged:      # 'Queen s University' (apostrophe lost upstream)
            merged[-1] += "s"
        elif token not in _PLACE_CONNECTORS:
            merged.append(token)
    return tuple(_fold_token(token) for token in merged)


def normalize(text: str) -> str:
    return " ".join(tokens(text))


def _distinctive(toks: Tokens) -> Tokens:
    return tuple(t for t in toks if t not in _GENERIC_TOKENS and len(t) >= 3 and not t.isdigit())


def distinctive_tokens(text: str) -> Tokens:
    """The words of *text* that say which place it is, not what kind:
    'University of Oldenburg' → ('oldenburg',); 'Imaging Center' → ()."""
    return _distinctive(tokens(text))


def _same_token(query: str, stored: str) -> Optional[bool]:
    """True: identical. False: one edit apart (long tokens only). None: different."""
    if query == stored:
        return True
    if (len(query) >= _MIN_FUZZY_TOKEN and len(stored) >= _MIN_FUZZY_TOKEN
            and OSA.distance(query, stored, score_cutoff=1) <= 1):
        return False
    return None


def _phrase_score(query: Tokens, stored: Tokens) -> float:
    """Score of *query* occurring as consecutive tokens of *stored*; 0 if not."""
    n = len(query)
    best = 0.0
    for start in range(len(stored) - n + 1):
        exact = True
        for offset, token in enumerate(query):
            same = _same_token(token, stored[start + offset])
            if same is None:
                break
            exact = exact and same
        else:
            best = max(best, SCORE_PHRASE if exact else SCORE_PHRASE_FUZZY)
            if best == SCORE_PHRASE:
                break
    return best


def _contains_all(query: Tokens, stored: Tokens) -> bool:
    return all(any(_same_token(t, s) is not None for s in stored) for t in query)


# ── Alias table ───────────────────────────────────────────────────────────────

# Alias entry → the other entries of its group, as (tokens, written form).
def _build_aliases() -> Dict[Tokens, List[Tuple[Tokens, str]]]:
    aliases: Dict[Tokens, List[Tuple[Tokens, str]]] = {}
    for group in _ALIAS_GROUPS:
        members = list({tokens(entry): entry for entry in group}.items())
        for member, _ in members:
            others = aliases.setdefault(member, [])
            for other in members:
                if other[0] != member and other not in others:
                    others.append(other)
    return aliases


_ALIASES = _build_aliases()
_UMBRELLA_MEMBERS: Dict[Tokens, List[Tuple[Tokens, str]]] = {
    tokens(parent): [(tokens(member), member) for member in members]
    for parent, members in _UMBRELLAS.items()
}


def _variants(term: str) -> List[Tuple[Tokens, float, str]]:
    """The term itself, then its aliases: (tokens, score factor, written form)."""
    own = tokens(term)
    written = (term or "").strip()
    if own and own[0] == "the":
        own = own[1:]
        written = re.sub(r"(?i)^the\s+", "", written)
    if not own:
        return []
    found = [(own, 1.0, written)]
    for alias, alias_written in _ALIASES.get(own, []) + _UMBRELLA_MEMBERS.get(own, []):
        if all(alias != f[0] for f in found):
            found.append((alias, ALIAS_FACTOR, alias_written))
    return found


def text_alternatives(term: str) -> List[str]:
    """Phrases for a full-text fallback search on the dataset text.

    The user's own term plus the long forms of its aliases, as written (the
    umlaut folding used for matching is not applied). Phrases shorter than
    four characters are dropped: as free text they collide with ordinary
    words, while the structured filter matches them as whole name tokens.
    """
    phrases: List[str] = []
    seen = set()
    for variant, _, written in _variants(term):
        if len("".join(variant)) >= _MIN_TEXT_PHRASE and variant not in seen:
            seen.add(variant)
            phrases.append(written)
    return phrases


# ── Index ─────────────────────────────────────────────────────────────────────

class InstitutionIndex:
    """Exact institution strings from the database, searchable by user term."""

    def __init__(self, names: Iterable[str]):
        self._entries: List[Tuple[str, Tokens]] = []
        seen = set()
        for name in names:
            if not isinstance(name, str) or not name.strip() or name in seen:
                continue
            seen.add(name)
            toks = tokens(name)
            if toks:
                self._entries.append((name, toks))

    def __len__(self) -> int:
        return len(self._entries)

    def resolve(self, term: str, limit: int = MAX_NAMES_PER_TERM) -> List[Tuple[str, float]]:
        """Stored names for *term*, best first, as (exact DB string, score 0..1)."""
        variants = _variants(term)
        if not variants:
            return []

        scores: Dict[str, float] = {}
        for variant, factor, _ in variants:
            for name, stored in self._entries:
                score = _phrase_score(variant, stored) * factor
                if score > scores.get(name, 0.0):
                    scores[name] = score

        if not scores:
            # No phrase anywhere: fall back to the distinctive words, any order.
            for variant, factor, _ in variants:
                key = _distinctive(variant)
                if not key:
                    continue
                for name, stored in self._entries:
                    if _contains_all(key, stored):
                        score = SCORE_TOKENS * factor
                        if score > scores.get(name, 0.0):
                            scores[name] = score

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        if len(ranked) > limit:
            log.info("Institution term %r matches %d names — too vague, ignored", term, len(ranked))
            return []
        return ranked


# ── Shared instance ───────────────────────────────────────────────────────────

_index: Optional[InstitutionIndex] = None


def set_names(names: Iterable[str]) -> InstitutionIndex:
    """Replace the shared index (the backend's database_stats, tests)."""
    global _index
    _index = InstitutionIndex(names)
    return _index


def get_index(fallback_names: Iterable[str] = ()) -> InstitutionIndex:
    """The shared index; built from *fallback_names* if the database load did not run."""
    global _index
    if _index is None:
        _index = InstitutionIndex(fallback_names)
    return _index

