"""Describing words in a plan: "spine in humans", "spinal cord MRI in vivo" (backend/vocabulary/words/describing_words.py).

drop_describing_words() takes the describing words out of the free text, the
scan terms and the topics. "human" moves to the species filter; "in vivo" and
"alive" go, since every dataset is that. A term left with nothing, or with
only what another condition already searches, goes as well: "human spine"
next to the scan term "spine" would require the word "spine" a second time
and drop the datasets that say only "spinal cord".
"""
from __future__ import annotations

import logging
from typing import List, Optional

from vocabulary.conditions.criteria import HUMAN
from vocabulary.words.describing_words import Stripped, strip_describing
from vocabulary.concepts.related_terms import same_words

from ..plan import ParticipantAttribute, PlanAnswer

log = logging.getLogger("preprocess")


def drop_describing_words(plan: PlanAnswer) -> PlanAnswer:
    """*plan* without its describing words."""
    plan = plan.model_copy(deep=True)
    changed: List[str] = []
    human = False

    def strip(term: str, where: str) -> Stripped:
        nonlocal human
        out = strip_describing(term)
        if out.changed:
            human = human or out.human
            changed.append(f"{where} {term!r} -> {out.text!r}")
        return out

    renamed = {}
    for requirement in plan.scan_requirements:
        terms = []
        for term in requirement.scan_terms:
            text = strip(term, "scan").text
            if text != term:
                renamed[term] = text
            if text and text not in terms:
                terms.append(text)
        requirement.scan_terms = terms
    plan.scan_requirements = [r for r in plan.scan_requirements if r.scan_terms]
    if renamed:
        kept_alternatives = []
        for entry in plan.scan_term_alternatives:
            entry.term = renamed.get(entry.term, entry.term)
            entry.alternatives = [a for a in (strip_describing(a).text for a in entry.alternatives) if a]
            if entry.term:
                kept_alternatives.append(entry)
        plan.scan_term_alternatives = kept_alternatives

    topics = []
    for topic in plan.topics:
        phrase = strip(topic.phrase, "topic").text
        if not phrase:
            continue
        topic.phrase = phrase
        topic.typed = strip_describing(topic.typed).text
        topic.alternatives = [a for a in (strip_describing(a).text for a in topic.alternatives) if a]
        topics.append(topic)
    plan.topics = topics

    if plan.description_search:
        left: Optional[str] = strip(plan.description_search, "description_search").text
        if left != plan.description_search:
            searched = {same_words(t) for r in plan.scan_requirements for t in r.scan_terms}
            searched |= {same_words(t) for g in plan.groups for t in g.terms(ParticipantAttribute.DIAGNOSIS)}
            searched |= {same_words(n) for t in plan.topics for n in (t.phrase, t.typed) if n}
            searched.discard("")
            if not left or same_words(left) in searched:
                left = None
                plan.description_alternatives = []
            plan.description_search = left
    if plan.description_alternatives:
        plan.description_alternatives = [a for a in (strip_describing(a).text
                                                     for a in plan.description_alternatives) if a]

    if human and not plan.species:
        plan.species = [HUMAN]
        changed.append(f"species -> [{HUMAN!r}]")
    for line in changed:
        log.info("describing words: %s", line)
    return plan
