"""A topic's vocabulary codes and its one condition (resolve_topic, resolve_topics).

The topics themselves and their alternatives are checked in topics.py (understand).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from vocabulary.concepts import senses as _senses
from vocabulary.text_search.text_terms import MODE_NEAR as _MODE_NEAR, MODE_SHORT as _MODE_SHORT, split_words as _split_words

from .. import service_layer_imports as _services
from ..plan import CatalogueField, PlanAnswer, ResolvedTopic, Topic
from .sql_writer import Condition, SqlWriter
from ..understand.topics import (
    _TOPIC_MAX_ALTERNATIVES,
    _TOPIC_MAX_LLM_ALTERNATIVES,
    _count_topic_matches,
    _filter_alternatives,
    _word_set,
)

log = logging.getLogger("preprocess")


def _topic_codes(
    topic: Topic, pick: Optional["_senses.SensePick"], not_meant: List[str], retriever: Any,
) -> Dict[str, float]:
    """Task codes for the whole phrase, never for the head word alone.

    The vocabulary also matches a phrase through one of its words: "cortical
    inhibition" reached the construct inhibition and with it stop-signal and
    go/no-go tasks. With qualifiers: when the phrase gives everything the
    head word alone gives, those codes came through the head and are
    dropped; what the qualifier added stays. A phrase that gives fewer or
    other codes than the head ("spatial memory" vs "memory") was narrowed by
    its qualifier and keeps them. The picked sense's own codes come after.
    """
    codes: Dict[str, float] = {}
    phrase = topic.phrase or topic.typed

    def lookup(term: str) -> Dict[str, float]:
        if retriever is None or not hasattr(retriever, "retrieve_for_field_multi_scored"):
            return {}
        # In memory (the vocabulary and, when loaded, the embedding models):
        # nothing here fails while the code is right.
        found = retriever.retrieve_for_field_multi_scored("task", [term])
        return {code: float(score) for pairs in found.values() for code, score in pairs}

    codes = lookup(phrase)
    head = (topic.head or "").strip()
    if codes and topic.qualifiers and head and _word_set(head) != _word_set(phrase):
        head_codes = lookup(head)
        if head_codes and set(head_codes) <= set(codes):
            codes = {code: score for code, score in codes.items() if code not in head_codes}
    if pick is not None:
        for code in pick.tasks:
            codes.setdefault(code, 1.0)
    excluded = set(pick.excluded_tasks) if pick is not None else set()
    # "simon" among the unwanted meanings removes simon_task.
    unwanted_words = {next(iter(w)) for w in map(_word_set, not_meant) if len(w) == 1}
    codes = {
        code: score for code, score in codes.items()
        if code not in excluded and not (set(code.lower().split("_")) & unwanted_words)
    }
    # Every code is kept: a cut at 20 dropped the codes after the 20th in file
    # order, not the worst ones.
    if codes:
        live, _miss = _services.verify_codes("task", list(codes), retriever)
        codes = {code: codes[code] for code in live}
    return codes


def _topic_phrase_terms(topic: Topic) -> List[str]:
    """The user's own subject: the phrase, and the typed form when it differs ("emo")."""
    terms = [topic.phrase or topic.typed]
    if topic.typed and _word_set(topic.typed) and _word_set(topic.typed) != _word_set(terms[0]):
        terms.append(topic.typed)
    return [t for t in terms if t]


def _topic_condition(resolved: ResolvedTopic) -> Condition:
    """One filter for a topic:

        EXISTS (task codes)
        OR text_match('<phrase>', 'near')
        OR ((text_match('<alternatives of several words>', 'near')
             OR text_match('<one-word alternatives>', 'short'))
            AND NOT text_match('<not meant>', 'near'))

    The phrase comes first: the uncertain tier relaxes only the first text
    search of a topic (services/uncertain/tier.py, relax_text_condition).

    The phrase is the user's own words and needs no guard. An alternative can
    also occur in a text about another meaning ("conflict resolution task" in
    a Stroop study); such a dataset fails this condition and the uncertain
    tier keeps it as probable (services/uncertain/tier.py).
    """
    sql = SqlWriter()
    coded = sql.any_file(sql.is_one_of(sql.stored(CatalogueField.TASK), resolved.codes), row=CatalogueField.TASK.stored.alias) if resolved.codes else None
    phrase_match = sql.text(_topic_phrase_terms(resolved.topic), _MODE_NEAR)
    # A one-word alternative is searched in the short fields only: anywhere in
    # a README, "aggression" also matched "the defacing was quite aggressive"
    # and an aggression questionnaire. Several words must stand together.
    phrases = [a for a in resolved.alternatives if len(_split_words(a)) > 1]
    words = [a for a in resolved.alternatives if len(_split_words(a)) == 1]
    alternative_match = sql.any_of([sql.text(phrases, _MODE_NEAR), sql.text(words, _MODE_SHORT)])
    if alternative_match:
        alternative_match = sql.all_of([alternative_match, sql.negate(sql.text(resolved.not_meant, _MODE_NEAR))])
    return sql.any_of([coded, phrase_match, alternative_match])


def resolve_topic(
    topic: Topic,
    retriever: Any = None,
    count_matches: Any = _count_topic_matches,
) -> ResolvedTopic:
    """Check a topic against the sense inventory, the vocabulary and the catalogue.

    - backend/vocabulary/lists/senses.yaml: a qualifier that picks a sense of the head adds that
      sense's phrases and task codes and excludes the other senses.
    - Alternatives are dropped when they are only the head word or a
      qualifier, name an excluded meaning, match no dataset, or (when the
      language model proposed them) match too many to say anything.
    - Task codes come from the whole phrase and the picked sense.
    """
    phrase = (topic.phrase or topic.typed).strip()
    qualifiers = list(topic.qualifiers)
    pick = _senses.pick_sense(topic.head or phrase, qualifiers, phrase=phrase)
    not_meant = list(dict.fromkeys(
        [n for n in topic.not_meant if n.strip()] + (pick.not_meant if pick else [])))
    not_meant_sets = [w for w in map(_word_set, not_meant) if w]

    base = _word_set(topic.head)
    for qualifier in qualifiers:
        base |= _word_set(qualifier)
    own = {_word_set(t) for t in _topic_phrase_terms(topic)}

    curated = list(pick.alternatives) if pick else []
    head = _word_set(topic.head)

    def topic_rule(alternative: str, words: frozenset) -> Optional[str]:
        # Never the head word alone; a qualifier alone ("social") only when
        # senses.yaml lists it as a phrase of the sense ("GABA").
        if words <= base and (alternative not in curated or words <= head):
            return "only the head word or a qualifier"
        if any(n <= words for n in not_meant_sets):
            return "names a meaning the search excludes"
        return None

    kept, dropped = _filter_alternatives(curated + topic.alternatives[:_TOPIC_MAX_LLM_ALTERNATIVES],
                                         own, set(curated), count_matches, topic_rule)

    codes = _topic_codes(topic, pick, not_meant, retriever)
    resolved = ResolvedTopic(
        topic=topic,
        sense=pick.sense.name if (pick and pick.sense) else None,
        scores=codes,
        alternatives=kept[:_TOPIC_MAX_ALTERNATIVES],
        dropped=dropped,
        not_meant=not_meant,
    )
    resolved.condition = _topic_condition(resolved)
    log.info(
        "Topic %r: sense=%s codes=%s alternatives=%s dropped=%s not_meant=%s",
        phrase, resolved.sense, resolved.codes, resolved.alternatives, dropped, not_meant,
    )
    return resolved


def resolve_topics(plan: PlanAnswer, retriever: Any = None,
                   count_matches: Any = _count_topic_matches) -> List[ResolvedTopic]:
    return [resolve_topic(t, retriever, count_matches)
            for t in plan.topics if (t.phrase or t.typed).strip()]
