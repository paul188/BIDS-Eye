"""Requests for related things: "Alzheimer's or related diseases".

A relation word (relation_words.yaml: "related", "similar", "and the like",
"X-like", ...) is no word to search. Searched, "related" matched every README
that says "related"; required next to a diagnosis it dropped datasets that
have the diagnosis (live, 2026-12-02: "alzheimers or related diseases" gave
fewer datasets than "alzheimers").

The words say: the thing named, and the things that share its nearest parent
in the vocabulary. This module reads that from a term

    split_relation("alzheimers or related diseases")
      -> look up ["alzheimers"], widen "alzheimers"
    split_relation("related dementias")
      -> look up ["dementias"], widen the term before it

and finds the relatives of a code from the `broader` links of
value_mappings.yaml (relatives()), for every field that has such links:
diagnosis, task, suffix, datatype. A field without them (sex, handedness,
names) keeps the term without the relation words and widens nothing.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

from vocabulary.vocabulary_lists import LISTS_DIR

log = logging.getLogger(__name__)

_WORDS_PATH = LISTS_DIR / "relation_words.yaml"

# The nearest parent of a code may be a broad one ("neurological" holds 56
# diagnoses). Relatives of more than this many codes are no answer to
# "related diseases": then nothing is widened.
MAX_RELATIVES = 25

_PUNCT = ".,;:()'\"!?"


@dataclass(frozen=True)
class _Words:
    likeness: Tuple[Tuple[str, ...], ...]
    about: frozenset
    prepositions: frozenset
    trailing: Tuple[Tuple[str, ...], ...]
    class_nouns: frozenset
    connectors: Tuple[Tuple[str, ...], ...]


def _phrases(values: Optional[Sequence[str]]) -> Tuple[Tuple[str, ...], ...]:
    # Longest first, so "similar ones" wins over "similar".
    out = {tuple(str(v).lower().split()) for v in values or () if str(v).strip()}
    return tuple(sorted(out, key=len, reverse=True))


@lru_cache(maxsize=1)
def words() -> _Words:
    """The word lists of relation_words.yaml. Without the file nothing is a relation word."""
    try:
        data = yaml.safe_load(_WORDS_PATH.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        log.warning("relation words not read from %s (%s): 'related' is searched as a word",
                    _WORDS_PATH, exc)
        data = {}
    return _Words(
        likeness=_phrases(data.get("likeness")),
        about=frozenset(str(w).lower() for w in data.get("about") or ()),
        prepositions=frozenset(str(w).lower() for w in data.get("prepositions") or ()),
        trailing=_phrases(data.get("trailing")),
        class_nouns=frozenset(str(w).lower() for w in data.get("class_nouns") or ()),
        connectors=_phrases(data.get("connectors")),
    )


def _bare(token: str) -> str:
    return token.lower().strip(_PUNCT)


def _starts_with(bare: Sequence[str], at: int, phrases: Sequence[Tuple[str, ...]]) -> int:
    """The length of the first phrase of *phrases* at bare[at:], else 0."""
    for phrase in phrases:
        if tuple(bare[at:at + len(phrase)]) == phrase:
            return len(phrase)
    return 0


def _without_connector_tail(tokens: List[str]) -> List[str]:
    """*tokens* without "and" / "or" / commas at their end."""
    w = words()
    tokens = list(tokens)
    while tokens:
        if tokens[-1] in (",", ";", "&", "+", "/"):
            tokens.pop()
            continue
        bare = [_bare(t) for t in tokens]
        cut = 0
        for phrase in w.connectors:
            if tuple(bare[-len(phrase):]) == phrase:
                cut = len(phrase)
                break
        if not cut:
            break
        del tokens[-cut:]
    if tokens:
        tokens[-1] = tokens[-1].rstrip(",;")
    return [t for t in tokens if t]

def same_words(text: str) -> str:
    """*text* reduced for comparing names: "Alzheimer's disease" and "alzheimers" agree."""
    out = []
    for word in re.findall(r"[a-z0-9]+(?:'s)?", (text or "").lower().replace("’", "'")):
        word = word.removesuffix("'s")
        if word in words().class_nouns:
            continue
        out.append(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return " ".join(out)


def _only_class_words(bare: Iterable[str]) -> bool:
    """True when *bare* names no thing of its own ("diseases", "other ones", "")."""
    return all(b in words().class_nouns or not b for b in bare)


def _after_connector(bare: Sequence[str], at: int) -> bool:
    """True when bare[:at] ends with "and" / "or" (or its last token ends with a comma)."""
    w = words()
    for phrase in w.connectors:
        if at >= len(phrase) and tuple(bare[at - len(phrase):at]) == phrase:
            return True
    return False


@dataclass(frozen=True)
class RelationSplit:
    """What a term with relation words asks for.

    lookup:          the terms to look up instead of it
    widen:           those of *lookup* whose relatives are asked for too
    widen_previous:  the relatives of the term before it are asked for
                     ("alzheimers", "related diseases")
    """
    lookup: List[str] = field(default_factory=list)
    widen: List[str] = field(default_factory=list)
    widen_previous: bool = False


def split_relation(term: str) -> Optional[RelationSplit]:
    """What *term* asks for when it holds relation words; None when it holds none.

    "alzheimers or related diseases" → lookup ["alzheimers"], widen it
    "alzheimers and other dementias" → lookup ["alzheimers", "dementias"], widen "alzheimers"
    "related diseases"               → lookup [], widen the previous term
    "related dementias"              → lookup ["dementias"], widen the previous term
    "diseases similar to ALS"        → lookup ["ALS"], widen it
    "n-back and similar"             → lookup ["n-back"], widen it
    "Parkinson-like disorders"       → lookup ["Parkinson"], widen it
    "related to memory"              → lookup ["memory"]   (what the data is about)
    "assessments related to memory"  → lookup ["memory"]
    "HIV associated dementia", "event-related potentials" → None
    """
    tokens = (term or "").replace(",", " , ").split()
    if not tokens:
        return None
    bare = [_bare(t) for t in tokens]
    w = words()

    # 1. A trailing phrase: "EEG and the like", "ADHD etc."
    for phrase in w.trailing:
        n = len(phrase)
        if len(bare) < n or tuple(bare[-n:]) != phrase:
            continue
        before = tokens[:-n]
        free = phrase[0] in ("of", "in", "from") or phrase[0].startswith("etc") or phrase[0] == "et"
        joined = bool(before) and (before[-1] in (",", ";") or _after_connector(bare, len(before)))
        if not (free or joined):
            continue
        anchor = " ".join(_without_connector_tail(before))
        if not anchor or _only_class_words(_bare(t) for t in anchor.split()):
            return RelationSplit(widen_previous=True)
        return RelationSplit(lookup=[anchor], widen=[anchor])

    # 2. "Parkinson-like disorders": X-like before class nouns only.
    for i, b in enumerate(bare):
        if b.endswith("-like") and len(b) > len("-like") + 1 and _only_class_words(bare[i + 1:]):
            stem = tokens[i][: len(tokens[i].rstrip(_PUNCT)) - len("-like")]
            anchor = " ".join(_without_connector_tail(tokens[:i]) + [stem])
            return RelationSplit(lookup=[anchor], widen=[anchor])

    # 3. A relation word: at the start, after a connector, or after a class noun.
    for i in range(len(bare)):
        n = _starts_with(bare, i, w.likeness)
        about = bare[i] in w.about
        if not n and not about:
            continue
        n = n or 1
        after_class = i > 0 and bare[i - 1] in w.class_nouns and bare[i - 1] not in ("and", "or")
        if not (i == 0 or _after_connector(bare, i) or tokens[i - 1] == "," or after_class):
            continue
        before = _without_connector_tail(tokens[:i])
        rest_at = i + n
        preposition = rest_at < len(bare) and bare[rest_at] in w.prepositions
        if preposition:
            rest_at += 1
        after_tokens = [t for t in tokens[rest_at:] if t != ","]
        while after_tokens and _bare(after_tokens[0]) in ("the", "a", "an"):
            after_tokens.pop(0)
        after = " ".join(after_tokens).strip(" ,;")
        after_bare = [_bare(t) for t in after_tokens]
        before_bare = [_bare(t) for t in before]
        word = " ".join(bare[i:i + n])

        if before and _only_class_words(before_bare):
            # "tasks similar to the n-back" widens; "assessments related to
            # memory" are memory assessments.
            if not after or _only_class_words(after_bare):
                return RelationSplit(widen_previous=True)
            about = preposition and word in w.about
            return RelationSplit(lookup=[after], widen=[] if about else [after])
        if not before:
            if not after or _only_class_words(after_bare):
                return RelationSplit(widen_previous=True)        # "related diseases"
            if preposition:
                # "similar to ALS" widens; "related to memory" is about memory.
                return RelationSplit(lookup=[after], widen=[] if word in w.about else [after])
            return RelationSplit(lookup=[after], widen_previous=True)   # "related dementias"
        anchor = " ".join(before)
        if not after or _only_class_words(after_bare):
            return RelationSplit(lookup=[anchor], widen=[anchor])  # "alzheimers or related diseases"
        return RelationSplit(lookup=[anchor, after], widen=[anchor])  # "alzheimers and other dementias"
    return None


def rewrite_terms(terms: Sequence[str], previous: Optional[str] = None) -> Tuple[List[str], Set[str]]:
    """*terms* without relation words, and the terms whose relatives are asked for.

    *previous* is the term before the first one (a term of an earlier list of
    the same field): "related diseases" alone in a list widens it.
    """
    out: List[str] = []
    widen: Set[str] = set()
    last = previous
    for term in terms:
        split = split_relation(term)
        if split is None:
            if term not in out:
                out.append(term)
            last = term
            continue
        if split.widen_previous:
            if last:
                widen.add(last)
            else:
                log.info("relation words with nothing named before them: %r", term)
        for t in split.lookup:
            if t not in out:
                out.append(t)
            last = t
        widen.update(split.widen)
    return out, widen


def strip_relation_text(text: str) -> str:
    """Free text without its relation words.

    "Alzheimer's disease or related diseases" → "Alzheimer's disease";
    "alzheimers and other dementias" → "alzheimers and dementias";
    "EEG and the like" → "EEG". A word that is no relation word where it
    stands ("event-related", "HIV associated dementia") stays.
    """
    if not text or not text.strip():
        return text
    w = words()
    tokens = text.replace(",", " , ").split()
    bare = [_bare(t) for t in tokens]
    keep = [True] * len(tokens)

    def drop_connector_before(at: int) -> None:
        j = at
        while j > 0 and (tokens[j - 1] in (",", ";") or _after_connector(bare, j)):
            n = 1 if tokens[j - 1] in (",", ";") else next(
                len(p) for p in w.connectors if j >= len(p) and tuple(bare[j - len(p):j]) == p)
            for k in range(j - n, j):
                keep[k] = False
            j -= n

    # Trailing phrases at the end, or before a comma.
    for phrase in w.trailing:
        n = len(phrase)
        for start in range(1, len(bare) - n + 1):
            end = start + n
            if tuple(bare[start:end]) != phrase or not all(keep[start:end]):
                continue
            if end < len(bare) and tokens[end] not in (",", ";"):
                continue
            free = phrase[0] in ("of", "in", "from") or phrase[0].startswith("etc")
            if not (free or tokens[start - 1] in (",", ";") or _after_connector(bare, start)):
                continue
            for k in range(start, end):
                keep[k] = False
            drop_connector_before(start)

    i = 0
    while i < len(bare):
        n = _starts_with(bare, i, w.likeness) or (1 if bare[i] in w.about else 0)
        if not n or not keep[i] or not (i == 0 or tokens[i - 1] == "," or _after_connector(bare, i)):
            i += 1
            continue
        j = i + n
        if j < len(bare) and bare[j] in w.prepositions:
            j += 1
        k = j
        while k < len(bare) and bare[k] in w.class_nouns and bare[k] not in ("and", "or"):
            k += 1
        if k == len(bare) or tokens[k] in (",", ";") or _after_connector(bare, k + 1):
            # "or related diseases": nothing named, the whole part goes.
            for m in range(i, k):
                keep[m] = False
            drop_connector_before(i)
        else:
            for m in range(i, j):
                keep[m] = False
        i = k if k > i else i + 1

    out = " ".join(t for t, k in zip(tokens, keep) if k)
    out = re.sub(r"\s+,", ",", out).strip(" ,;")
    return out


# ── Relatives in the vocabulary ──────────────────────────────────────────────

@lru_cache(maxsize=None)
def _tree(category: str) -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, List[str]]]:
    """(code → key, key → broader keys, key → child keys) of one vocabulary field."""
    try:
        from vocabulary.concepts.yaml_to_llamaindex import broader_db
    except ImportError as exc:
        log.warning("vocabulary not available (%s): related terms are not widened", exc)
        return {}, {}, {}
    entries = broader_db.get(category) or {}
    key_of: Dict[str, str] = {}
    parents: Dict[str, List[str]] = {}
    children: Dict[str, List[str]] = {}
    for key, (code, broader) in entries.items():
        if code:
            key_of.setdefault(code, key)
        parents[key] = list(broader)
        for parent in broader:
            children.setdefault(parent, []).append(key)
    return key_of, parents, children


def _codes_under(category: str, key: str) -> List[str]:
    """The standard codes of *key* and everything below it (KINDOF links only)."""
    _, _, children = _tree(category)
    from vocabulary.concepts.yaml_to_llamaindex import broader_db
    entries = broader_db.get(category) or {}
    out: List[str] = []
    seen = {key}
    stack = [key]
    while stack:
        current = stack.pop(0)
        code = (entries.get(current) or (None, []))[0]
        if code and code not in out:
            out.append(code)
        for child in children.get(current, []):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return out


def relatives(category: str, code: str, limit: int = MAX_RELATIVES) -> List[str]:
    """The codes that share the nearest parent of *code* in *category*, itself excluded.

    The nearest parent is the direct parent with the fewest codes below it
    that holds some other code: Alzheimer's disease has "degenerative
    dementia" (4 codes) and "neurodegenerative" (11); its relatives are the
    dementias. Grandparents are never used: type 1 diabetes is alone in its
    group, and the group above ("physical health") would have made
    overweight and fibromyalgia its relatives. [] when no direct parent holds
    another code, when the nearest one holds more than *limit* codes, or when
    the field has no links.
    """
    key_of, parents, _ = _tree(category)
    key = key_of.get(code)
    if key is None:
        return []
    found = _tree_relatives(category, code, key, parents.get(key, []), limit)
    if not found and category == "task":
        found = _construct_relatives(code, limit)
    return found


def _tree_relatives(category: str, code: str, key: str, direct: List[str], limit: int) -> List[str]:
    """relatives() from the KINDOF links of value_mappings.yaml."""
    groups = [(p, [c for c in _codes_under(category, p) if c != code]) for p in direct]
    groups = [(p, codes) for p, codes in groups if codes]
    if not groups:
        return []
    smallest = min(len(codes) for _, codes in groups)
    if smallest > limit:
        return []
    out: List[str] = []
    for _, codes in groups:
        if len(codes) == smallest:
            out.extend(c for c in codes if c not in out)
    return out


@lru_cache(maxsize=1)
def _constructs_of_tasks() -> Dict[str, List[str]]:
    """task code → the Cognitive Atlas constructs it measures (measures_db reversed)."""
    try:
        from vocabulary.concepts.yaml_to_llamaindex import measures_db
    except ImportError:
        return {}
    out: Dict[str, List[str]] = {}
    for construct, tasks in measures_db.items():
        for task in tasks:
            out.setdefault(task, []).append(construct)
    return out


def _construct_relatives(code: str, limit: int) -> List[str]:
    """The other tasks that measure the most specific construct *code* measures.

    The task tree is shallow: most tasks sit in groups of 100 and more
    ("sensory and perception"). The Cognitive Atlas says what a task measures:
    the n-back measures working-memory updating, and so do five other tasks.
    The construct with the fewest other tasks wins; ties are joined.
    """
    from vocabulary.concepts.yaml_to_llamaindex import measures_db
    groups = [[t for t in measures_db.get(c, []) if t != code]
              for c in _constructs_of_tasks().get(code, [])]
    groups = [g for g in groups if g]
    if not groups:
        return []
    smallest = min(len(g) for g in groups)
    if smallest > limit:
        return []
    out: List[str] = []
    for g in groups:
        if len(g) == smallest:
            out.extend(t for t in g if t not in out)
    return out
