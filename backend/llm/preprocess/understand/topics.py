"""Topics: a qualified subject, searched as one unit; description alternatives.

The checks of the plan's topics and alternatives (check_plan, understand).
Their codes and conditions are topic_lookup.py (resolve).
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from vocabulary.text_search.text_terms import (
    MODE_NEAR as _MODE_NEAR,
    searched_words as _searched_words,
    split_words as _split_words,
)
from vocabulary.concepts import other_words as _other_words
from vocabulary.concepts import senses as _senses
from vocabulary.concepts import shorthands as _shorthands
from vocabulary.lookup.retriever import is_shorthand as _is_shorthand, shorthand_meanings as _shorthand_meanings

from .. import service_layer_imports as _services
from ..settings import settings_obj
from ..plan import CheckedPlan, PlanAnswer, ScanRequirement, TermAlternatives, Topic

log = logging.getLogger("preprocess")


# Alternatives taken from the language model, and searched in total.
_TOPIC_MAX_LLM_ALTERNATIVES = 8


_TOPIC_MAX_ALTERNATIVES = 16


def _stem(part: str) -> str:
    if len(part) > 4 and part.endswith("ies"):
        return part[:-3] + "y"
    if len(part) > 3 and part.endswith("s") and not part.endswith("ss"):
        return part[:-1]
    return part


def _word_set(text: str) -> frozenset:
    """Content words of *text*, plural folded: "social conflicts" → {social, conflict}."""
    return frozenset(_stem(part) for word in _split_words(text or "") for part in word)


def _count_topic_matches(alternatives: List[str],
                         allowed_forms: Optional[Dict[str, List[str]]] = None) -> Optional[List[int]]:
    """Datasets matching each alternative, from the backend's full-text search; None if unknown.

    *allowed_forms*: word forms decided for this question; such a word is
    counted in those forms, as it will be searched.
    """
    try:
        tsquery = _services.tsquery()  # backend/services; absent outside the API
    except ImportError:
        return None
    # None when the catalogue cannot answer (count_matches catches that).
    if allowed_forms:
        return tsquery.count_matches(alternatives, _MODE_NEAR, allowed_forms)
    return tsquery.count_matches(alternatives, _MODE_NEAR)


def _is_ambiguity_topic(topic: Topic) -> bool:
    """A topic the search treats as one: its head has senses, or the user abbreviated it.

    On the 167 development questions of 2026-11-14 the language model also
    made topics of plain subjects ("sign language processing", "gambling
    choices") and listed unwanted meanings for nearly all of them; searching
    those as topics lost recall (47% → 38% on the 24 such questions). The
    gains on the ambiguity questions came from heads in backend/vocabulary/lists/senses.yaml and
    from abbreviations ("emo").
    """
    phrase = topic.phrase or topic.typed
    if _senses.senses_of(topic.head or phrase):
        return True
    return bool(topic.typed) and bool(_word_set(topic.typed)) \
        and _word_set(topic.typed) != _word_set(phrase)


def _keep_ambiguity_topics(plan: PlanAnswer) -> PlanAnswer:
    """Hand every other topic back to the scan-term path it had before topics existed."""
    plan = plan.model_copy(deep=True)
    kept: List[Topic] = []
    for topic in plan.topics:
        if _is_ambiguity_topic(topic):
            kept.append(topic)
            continue
        term = topic.phrase or topic.typed
        if term and not any(term in r.scan_terms for r in plan.scan_requirements):
            plan.scan_requirements.append(ScanRequirement(scan_terms=[term]))
    plan.topics = kept
    return plan


def _detach_topic_terms(plan: PlanAnswer) -> PlanAnswer:
    """Remove scan terms and description words that only repeat a topic.

    The topic searches them as one unit; a scan term "conflict" next to the
    topic "social conflict" would bring the head word back on its own.
    """
    names = [_word_set(name) for t in plan.topics for name in (t.phrase, t.typed) if name]
    names = [n for n in names if n]
    if not names:
        return plan
    plan = plan.model_copy(deep=True)

    def covered(term: str) -> bool:
        words = _word_set(term)
        return bool(words) and any(words <= name for name in names)

    for requirement in plan.scan_requirements:
        requirement.scan_terms = [t for t in requirement.scan_terms if not covered(t)]
    plan.scan_requirements = [r for r in plan.scan_requirements if r.scan_terms]
    if plan.description_search and covered(plan.description_search):
        plan.description_search = None
    return plan


_DESCRIPTION_MAX_ALTERNATIVES = 8


def _listed_forms(term: str) -> Optional[List[str]]:
    """The listed other words for *term*; None when it is no shorthand and has none listed.

    What a shorthand stands for is listed (backend/vocabulary/lists/shorthands.yaml, the
    vocabulary), not asked from the language model: it read "APT" as
    "Arterial Perfusion Tagging" (2026-11-23). Other words for a plain word
    are listed in value_mappings.yaml (other_words), because the model gives
    them only some of the time.
    """
    term = (term or "").strip()
    if not term:
        return None
    if _is_shorthand(term):
        return _shorthands.written_out(term)
    return _other_words.listed(term) or None


def _unknown_shorthand(term: str) -> bool:
    """A shorthand no listing explains: whatever the model proposes for it is a guess."""
    term = (term or "").strip()
    return bool(term) and _is_shorthand(term) and not _shorthand_meanings(term)


def _filter_alternatives(alternatives: List[str], own: Set[frozenset], exempt: Set[str],
                         count_matches: Any,
                         rule: Optional[Callable[[str, frozenset], Optional[str]]] = None,
                         ) -> Tuple[List[str], Dict[str, str]]:
    """The *alternatives* worth searching, and the dropped ones with the reason.

    Skipped: repeats, and the user's own words (*own*, word sets). Dropped:
    what *rule* gives a reason for, alternatives the search cuts to one word,
    those no dataset uses, and those too many datasets use to say anything
    (TOPIC_MAX_ALTERNATIVE_MATCHES). *exempt* (listed or curated) are never cut or too
    common. Without counts (outside the backend) they are kept unchecked.
    """
    dropped: Dict[str, str] = {}
    kept: List[str] = []
    seen: set = set()
    for alternative in alternatives:
        words = _word_set(alternative)
        if not words or words in seen or words in own:
            continue
        seen.add(words)
        reason = rule(alternative, words) if rule else None
        if reason:
            dropped[alternative] = reason
        elif alternative not in exempt and len(_searched_words(alternative)) < 2 <= len(_split_words(alternative)):
            # "after seizure" for "postictal state" is searched as "seizure":
            # 25 epilepsy datasets, none about the postictal state (live,
            # 2026-11-23).
            dropped[alternative] = "one word is left once the search drops its stop words"
        else:
            kept.append(alternative)

    counts = count_matches(kept) if (kept and count_matches) else None
    if counts is not None and len(counts) == len(kept):
        limit = settings_obj.TOPIC_MAX_ALTERNATIVE_MATCHES
        checked = []
        for alternative, count in zip(kept, counts):
            if count == 0:
                dropped[alternative] = "no dataset uses it"
            elif count > limit and alternative not in exempt:
                dropped[alternative] = f"too common ({count} datasets)"
            else:
                checked.append(alternative)
        kept = checked
    return kept, dropped


def _checked_alternatives(own_text: str, alternatives: List[str],
                          count_matches: Any) -> "tuple[List[str], Dict[str, str]]":
    """The alternatives worth searching for *own_text*, and the dropped ones with the reason.

    Dropped: repeats of the user's own words, alternatives no dataset uses,
    and those too many datasets use to say anything (TOPIC_MAX_ALTERNATIVE_MATCHES).
    Without counts (outside the backend) they are kept unchecked.

    A shorthand's listed written-out forms (_listed_forms) come first and
    are never too common. For a shorthand no listing explains, the given
    alternatives are guesses and are dropped.
    """
    dropped: Dict[str, str] = {}
    listed = _listed_forms(own_text) or []
    if _unknown_shorthand(own_text):
        dropped.update(dict.fromkeys(alternatives, "no listing says what the shorthand stands for"))
        alternatives = []
    # Listed forms first, then what the model proposed for a meaning it was told.
    alternatives = listed + [a for a in alternatives if a not in listed]
    own = _word_set(own_text or "")
    if not own:
        return [], dropped
    kept, gone = _filter_alternatives(alternatives[:_DESCRIPTION_MAX_ALTERNATIVES], {own}, set(listed),
                                      count_matches)
    return kept, {**dropped, **gone}


def check_description_alternatives(plan: PlanAnswer,
                                   count_matches: Any = _count_topic_matches) -> Tuple[List[str], Dict[str, str]]:
    """Keep the other words for description_search that are worth searching.

    "dead people" found nothing: the datasets say "post-mortem" and "ex vivo"
    (2026-11-15). The language model lists such words in
    description_alternatives; like a topic's alternatives they are dropped
    when they only repeat the user's words, match no dataset, or match too
    many to say anything (TOPIC_MAX_ALTERNATIVE_MATCHES). Without counts (outside the
    backend) they are kept unchecked.

    Returns the kept alternatives, and the dropped ones with the reason.
    """
    kept, dropped = _checked_alternatives(plan.description_search or "", plan.description_alternatives,
                                          count_matches)
    if kept or dropped:
        log.info("Description search %r: alternatives=%s dropped=%s",
                 plan.description_search, kept, dropped)
    return kept, dropped


def check_scan_term_alternatives(plan: PlanAnswer, count_matches: Any = _count_topic_matches,
                                 ) -> Tuple[List[TermAlternatives], Dict[str, str]]:
    """Keep the other words for each scan term that are worth searching.

    Datasets name a task family by its instances: an ERP study says "oddball"
    or "P300", a natural-image study "ImageNet" or "photographs". The model
    lists such words per scan term (scan_term_alternatives); they are checked
    like description_alternatives. Entries for a term that is no longer a
    scan term are dropped.

    Returns the kept entries, and the dropped alternatives with the reason.
    """
    dropped: Dict[str, str] = {}
    scan_terms = {t.strip().lower() for r in plan.scan_requirements for t in r.scan_terms}
    kept_entries = []
    entries = list(plan.scan_term_alternatives)
    have = {entry.term.strip().lower() for entry in entries}
    for requirement in plan.scan_requirements:
        for term in requirement.scan_terms:
            if term.strip().lower() not in have and _listed_forms(term):
                have.add(term.strip().lower())
                entries.append(TermAlternatives(term=term, alternatives=[]))
    for entry in entries:
        if entry.term.strip().lower() not in scan_terms:
            continue
        kept, gone = _checked_alternatives(entry.term, entry.alternatives, count_matches)
        dropped.update({f"{entry.term}: {k}": v for k, v in gone.items()})
        if kept or gone:
            log.info("Scan term %r: alternatives=%s dropped=%s", entry.term, kept, gone)
        if kept:
            kept_entries.append(TermAlternatives(term=entry.term, alternatives=kept))
    return kept_entries, dropped


def check_plan(plan: PlanAnswer, count_matches: Any = _count_topic_matches) -> CheckedPlan:
    """The plan with only the description and scan-term alternatives worth searching."""
    description, dropped = check_description_alternatives(plan, count_matches)
    scan_terms, dropped_scan = check_scan_term_alternatives(plan, count_matches)
    return CheckedPlan.model_validate({**plan.model_dump(), "description_alternatives": description,
                                       "scan_term_alternatives": scan_terms,
                                       "dropped_alternatives": {**dropped, **dropped_scan}})
