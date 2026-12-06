"""Relation words in a plan: "Alzheimer's or related diseases" (backend/vocabulary/related_terms.py).

rewrite_relation_words() takes the relation words out of every term the
vocabulary looks up (diagnoses, scan terms, names) and out of the free text,
and says which terms ask for their relatives too. widen_related() adds those
relatives to the codes the lookup found, at a lower score than the codes the
user named.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Set, Tuple

from related_terms import relatives, rewrite_terms, strip_relation_text, words

from .plan import ParticipantAttribute, PlanAnswer

log = logging.getLogger("preprocess")

# A relative is a weaker answer than the thing named (an exact match scores 1.0).
RELATED_SCORE = 0.8


def _same_words(text: str) -> str:
    """*text* reduced for comparing names: "Alzheimer's disease" and "alzheimers" agree."""
    out = []
    for word in re.findall(r"[a-z0-9]+(?:'s)?", (text or "").lower().replace("’", "'")):
        word = word.removesuffix("'s")
        if word in words().class_nouns:
            continue
        out.append(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return " ".join(out)


def rewrite_relation_words(plan: PlanAnswer) -> Tuple[PlanAnswer, Set[str]]:
    """*plan* without relation words, and the terms to widen to their relatives.

    A diagnosis or scan list that only said "related diseases" widens the
    term before it, also across groups and requirements. A criterion,
    group or scan requirement left without terms is dropped. The free text
    loses its relation words; when what is left only repeats a looked-up
    term ("Alzheimer's disease" next to the diagnosis "alzheimers"), the
    diagnosis or scan condition already searches it, and as a second
    condition it would drop the datasets that have only a relative.
    """
    plan = plan.model_copy(deep=True)
    widen: Set[str] = set()
    changed: List[str] = []

    previous: Optional[str] = None
    for group in plan.groups:
        for criterion in group.criteria:
            if criterion.attribute != ParticipantAttribute.DIAGNOSIS or not criterion.terms:
                continue
            terms, asked = rewrite_terms(criterion.terms, previous)
            if terms != criterion.terms:
                changed.append(f"diagnosis {criterion.terms!r} -> {terms!r}")
            criterion.terms = terms
            widen |= asked
            previous = terms[-1] if terms else previous
        group.criteria = [c for c in group.criteria
                          if c.attribute == ParticipantAttribute.AGE or c.terms]
    plan.groups = [g for g in plan.groups if g.criteria or g.min_subjects is not None]

    previous = None
    for requirement in plan.scan_requirements:
        terms, asked = rewrite_terms(requirement.scan_terms, previous)
        if terms != requirement.scan_terms:
            changed.append(f"scan {requirement.scan_terms!r} -> {terms!r}")
        requirement.scan_terms = terms
        widen |= asked
        previous = terms[-1] if terms else previous
    plan.scan_requirements = [r for r in plan.scan_requirements if r.scan_terms]

    # Names have no vocabulary links: their relation words only go.
    for name in ("author_names", "funding_terms", "institution_terms", "excluded_institution_terms"):
        terms = getattr(plan, name)
        cleaned, _ = rewrite_terms(terms)
        if cleaned != terms:
            changed.append(f"{name} {terms!r} -> {cleaned!r}")
            setattr(plan, name, cleaned)

    if plan.description_search:
        text = strip_relation_text(plan.description_search)
        if text != plan.description_search:
            looked_up = {_same_words(t) for g in plan.groups for t in g.terms(ParticipantAttribute.DIAGNOSIS)}
            looked_up |= {_same_words(t) for r in plan.scan_requirements for t in r.scan_terms}
            looked_up.discard("")
            if not text or _same_words(text) in looked_up:
                text = ""
                plan.description_alternatives = []
            changed.append(f"description_search {plan.description_search!r} -> {text!r}")
            plan.description_search = text or None
    if plan.description_alternatives:
        plan.description_alternatives = [a for a in (strip_relation_text(a)
                                                     for a in plan.description_alternatives) if a]

    for line in changed:
        log.info("relation words: %s", line)
    if widen:
        log.info("relation words: relatives asked for %s", sorted(widen))
    return plan, widen


def widen_related(rag_results: Dict[str, Dict[str, List[str]]],
                  rag_scores: Dict[str, Dict[str, float]],
                  widen: Set[str]) -> None:
    """Add the relatives of each widened term's codes to its codes (in place).

    The relatives follow the term's own codes, so the first code still names
    what the user named. They score RELATED_SCORE unless the lookup scored
    them higher.
    """
    if not widen:
        return
    for field, term_map in rag_results.items():
        for term in widen & set(term_map):
            codes = term_map[term]
            extra: List[str] = []
            for code in codes:
                extra.extend(c for c in relatives(field, code) if c not in codes and c not in extra)
            if not extra:
                continue
            term_map[term] = codes + extra
            scores = rag_scores.setdefault(field, {})
            for code in extra:
                scores.setdefault(code, RELATED_SCORE)
            log.info("relation words: %s %r widened by %s", field, term, extra)
