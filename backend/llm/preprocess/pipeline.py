"""The full pipeline: question → PlanAnswer → CheckedPlan → RAG → AugmentedQueryPlan (run_pipeline)."""
from __future__ import annotations

import functools
import logging
import re
from typing import Any, Collection, Dict, List, Tuple, TypeVar
from vocabulary.concepts import reference_vocabulary as _reference_vocabulary

from . import service_layer_imports as _services
from .plan import AugmentedQueryPlan, ParticipantAttribute, ParticipantGroup, PlanAnswer, CatalogueField, RagResults, ScanRequirement
from .understand.initial_plan import plan_with_kept_forms
from .understand.query_string_processing import Answers, StemCollisions
from .resolve.rag import build_rag_requests
from .resolve.topic_lookup import resolve_topics
from .understand.topics import _count_topic_matches, _detach_topic_terms, _keep_ambiguity_topics, check_plan
from .resolve.augment import augment_with_rag
from .resolve.related import rewrite_relation_words, widen_related
from .understand.describing import drop_describing_words
from vocabulary.words.describing_words import strip_describing

log = logging.getLogger("preprocess")


# Words that say a name is a person: "datasets by Huntington", "the Wilson lab".
_AUTHOR_CUE_RE = re.compile(
    r"\b(?:by|authors?|authored|lab|labs|laborator(?:y|ies)|team|et\s+al|published|"
    r"uploaded|contributed|investigators?|researchers?|scientists?|pi)\b",
    re.IGNORECASE,
)


_Plan = TypeVar("_Plan", bound=PlanAnswer)


def _logged(step: str, before: PlanAnswer, after: _Plan) -> _Plan:
    """*after*, with the fields *step* changed logged."""
    old, new = before.model_dump(), after.model_dump()
    for field in new:
        if old.get(field) != new[field]:
            log.info("%s changed %s: %r → %r", step, field, old.get(field), new[field])
    return after


def _names_that_are_conditions(plan: PlanAnswer, question: str, retriever: Any) -> PlanAnswer:
    """Move a name the model took for an author to the disease or task it names.

    "rasmussen" alone was read as an author, and the name lookup then picked
    "Rasmus Sinn" (2026-11-18). A name that is exactly a known disease or
    task (curated vocabulary, or MeSH / Cognitive Atlas through
    backend/vocabulary/concepts/reference_vocabulary.py) is searched as that disease or task, unless
    the question says it is a person ("by", "lab", "authors" ...) and the
    catalogue has an author of that name.
    """
    if retriever is None or not plan.author_names or not hasattr(retriever, "known_concept"):
        return plan
    plan = plan.model_copy(deep=True)
    says_person = bool(_AUTHOR_CUE_RE.search(question or ""))
    kept: List[str] = []
    moved: List[Tuple[str, str, str]] = []          # (name, field, label)
    for name in plan.author_names:
        concept = retriever.known_concept(name)
        if concept is None and not retriever.retrieve_for_field("author", name):
            # No such author: a misspelt disease surname ("rasmussehn").
            surname = _reference_vocabulary.near_surname(name)
            if surname:
                concept = retriever.known_concept(surname)
                name = surname if concept else name
        if concept is None or (says_person and retriever.retrieve_for_field("author", name)):
            kept.append(name)
            continue
        field, label = concept
        if field == "diagnosis":
            if not plan.cohorts:
                plan.groups.append(ParticipantGroup(group_name="patient_group"))
            plan.cohorts[0].add_terms(ParticipantAttribute.DIAGNOSIS, [name])
        else:
            plan.scan_requirements.append(ScanRequirement(scan_terms=[name]))
        moved.append((name, field, label))
        log.info("Name %r is the %s %r, not an author", name, field, label)
    if not moved:
        return plan
    plan.author_names = kept
    readings = "; ".join(
        f"'{name}' is the {'diagnosis' if field == 'diagnosis' else 'task'} {label}, not an author"
        for name, field, label in moved
    )
    summary = plan.natural_language_summary or ""
    if not kept and re.search(r"\bauthor", summary, re.IGNORECASE):
        parts = [f"participants with {label}" if field == "diagnosis"
                 else f"the {label}" + ("" if re.search(r"\b(task|test|paradigm)\b", label, re.I)
                                       else " task")
                 for _name, field, label in moved]
        summary = "Find datasets with " + " and ".join(parts) + "."
    plan.natural_language_summary = f"{summary} ({readings}.)".strip()
    return plan


# Fields that limit or shape the search no further than the species does.
_NOT_A_SEARCH = frozenset({"natural_language_summary", "species", "request_wishes", "group_operator"})


def _searches_only_species(plan: PlanAnswer) -> bool:
    """True when *plan* limits the species and nothing else."""
    if not plan.species:
        return False
    empty = PlanAnswer(natural_language_summary="").model_dump()
    return all(value == empty.get(name) for name, value in plan.model_dump().items()
               if name not in _NOT_A_SEARCH)


def _plan(query: str, stems: StemCollisions) -> Tuple[PlanAnswer, Answers]:
    """The planner's plan for *query* and its kept forms (plan_with_kept_forms);
    without its describing words when the plan limits only the species.

    For "datasets about the spinal cord in humans" the planner kept
    species human and dropped the spine, on every try and with a note
    saying so (1,815 results, 2026-12-05). Without "in humans" it plans the
    spine; the species of the first plan is kept.
    """
    plan, kept_forms = plan_with_kept_forms(query, stems)
    shorter = strip_describing(query).text
    if not _searches_only_species(plan) or not shorter or shorter == query:
        return plan, kept_forms
    # The same stem collisions: those of the whole question.
    second, second_kept_forms = plan_with_kept_forms(shorter, stems)
    if _searches_only_species(second) or second.model_dump() == PlanAnswer(
            natural_language_summary=second.natural_language_summary).model_dump():
        log.info("Plan limited only the species; %r names nothing more", shorter)
        return plan, kept_forms
    log.info("Plan limited only the species; planned %r instead", shorter)
    second.species = list(dict.fromkeys(second.species + plan.species))
    second.natural_language_summary = plan.natural_language_summary
    return second, second_kept_forms


def run_pipeline(
    query: str,
    retriever: Any = None,
    available_columns: Collection[str] = (),
) -> AugmentedQueryPlan:
    """
    End-to-end: parse query → RAG lookup → return AugmentedQueryPlan.

    `retriever` should be a MetadataRetriever (backend/vocabulary/lookup/retriever.py).
    If None, the RAG step is skipped.

    Scan terms are resolved across datatype + suffix + task simultaneously
    using retrieve_scan_terms() when available, falling back to per-field
    retrieve_for_field_multi() calls otherwise.
    """
    # Words whose stem also matches unrelated words ("ageing" and "age"): the
    # model sees the catalogue's forms and picks the ones meant (query_string_processing.py).
    stems = StemCollisions.look_up(query)
    plan, kept_forms = _plan(query, stems)
    decided = stems.decide(kept_forms)
    # "Alzheimer's or related diseases": the relation words are no search
    # words; the named terms are widened to their relatives after the lookup.
    plan, widen = rewrite_relation_words(plan)
    # "spine in humans", "MRI in vivo": species or true of every dataset, no search words.
    plan = drop_describing_words(plan)
    plan = _logged("Name check", plan, _names_that_are_conditions(plan, query, retriever))
    plan = _logged("Topic check", plan, _keep_ambiguity_topics(plan))
    plan = _logged("Topic terms", plan, _detach_topic_terms(plan))
    count_matches = (functools.partial(_count_topic_matches, allowed_forms=decided)
                     if decided else _count_topic_matches)
    topics = resolve_topics(plan, retriever, count_matches)
    checked = _logged("Alternatives check", plan, check_plan(plan, count_matches))

    def finished(augmented: AugmentedQueryPlan) -> AugmentedQueryPlan:
        augmented.allowed_forms = decided
        stems.log_undecided_words(augmented.augmented_question, decided)
        return augmented

    if retriever is None:
        return finished(augment_with_rag(
            checked, available_columns=available_columns, topics=topics))

    rag_requests = build_rag_requests(checked)
    rag_results: Dict[str, Dict[str, List[str]]] = {}
    # {field: {code: best_score}} — captured when the retriever exposes the
    # *_scored methods; drives relevance ranking downstream.
    rag_scores: Dict[str, Dict[str, float]] = {}

    def _record_scores(field: str, pairs: List[tuple]) -> None:
        cur = rag_scores.setdefault(field, {})
        for code, score in pairs:
            if score > cur.get(code, 0.0):
                cur[code] = score

    for req in rag_requests:
        if req.field is None:
            # Multi-field lookup: datatype + suffix + task in one pass
            if hasattr(retriever, "retrieve_scan_terms_scored"):
                scan_scored = retriever.retrieve_scan_terms_scored(req.terms)
                for field, term_map in scan_scored.items():
                    for term, pairs in term_map.items():
                        rag_results.setdefault(field, {})[term] = [c for c, _ in pairs]
                        _record_scores(field, pairs)
                continue
            scan_resolved: Dict[str, Dict[str, List[str]]]
            if hasattr(retriever, "retrieve_scan_terms"):
                scan_resolved = retriever.retrieve_scan_terms(req.terms)
            else:
                # Fallback for retrievers that don't yet have retrieve_scan_terms
                scan_resolved = {}
                for field in _services.fields().FILE_FIELDS:
                    if hasattr(retriever, "retrieve_for_field_multi"):
                        tm = retriever.retrieve_for_field_multi(field, req.terms)
                    else:
                        cat_key = field + "s"
                        tm = {}
                        for term in req.terms:
                            hints = retriever.retrieve(f"{field}: {term}")
                            codes = hints.get(cat_key, [])[:10]
                            if codes:
                                tm[term] = codes
                    if tm:
                        scan_resolved[field] = tm
            # Spread per-field results into rag_results
            for field, term_map in scan_resolved.items():
                if term_map:
                    rag_results.setdefault(field, {}).update(term_map)

        else:
            # Single-field lookup
            if hasattr(retriever, "retrieve_for_field_multi_scored"):
                scored_map = retriever.retrieve_for_field_multi_scored(
                    req.field.value, req.terms
                )
                term_map = {}
                for term, pairs in scored_map.items():
                    term_map[term] = [c for c, _ in pairs]
                    _record_scores(req.field.value, pairs)
                if term_map:
                    rag_results[req.field.value] = term_map
                continue
            if hasattr(retriever, "retrieve_for_field_multi"):
                term_map = retriever.retrieve_for_field_multi(
                    req.field.value, req.terms
                )
            else:
                cat_key = req.field.value + "s"
                term_map = {}
                for term in req.terms:
                    hints = retriever.retrieve(f"{req.field.value}: {term}")
                    codes = hints.get(cat_key, [])[:10]
                    if codes:
                        term_map[term] = codes
            if term_map:
                rag_results[req.field.value] = term_map

    widen_related(rag_results, rag_scores, widen)

    # DB back-check: remove codes that no dataset has and surface them as
    # DB_MISS warnings so the SQL model omits those filters. In the API the
    # backend's cache of coded values answers (_services.verify_codes).
    db_miss_terms: Dict[str, List[str]] = {}
    for field in list(rag_results.keys()):
        term_map = rag_results[field]
        new_term_map: Dict[str, List[str]] = {}
        for term, codes in term_map.items():
            if field == CatalogueField.DIAGNOSIS.value:
                # A diagnosis keeps the codes no participant row carries yet:
                # they cost nothing in the IN list, and the first code names
                # the diagnosis, so the diagnosis line searches its words in
                # the dataset titles and labels. With them dropped, "TLE"
                # (tle and mtle have no rows) was read as its narrower
                # hippocampal sclerosis only (2026-11-23). As a DB MISS the
                # SQL model was told to use the parent code: "frontotemporal
                # dementia" became every dementia (2026-11-17).
                new_term_map[term] = codes
                continue
            live, miss = _services.verify_codes(field, codes, retriever)
            if miss:
                db_miss_terms.setdefault(field, []).extend(miss)
            if live:
                new_term_map[term] = live
            elif not live and codes:
                # All codes for this term are DB misses — term is unresolvable
                db_miss_terms.setdefault(field, []).extend(codes)
        rag_results[field] = new_term_map

    # Collect terms that were requested but returned no codes — surface as warnings
    # so the SQL model does not fall back to ILIKE on canonical-code columns.
    unresolved: Dict[str, List[str]] = {}
    for req in rag_requests:
        if req.field is None:
            resolved_scan: set[str] = set()
            for sf in _services.fields().FILE_FIELDS:
                resolved_scan.update(rag_results.get(sf, {}).keys())
            missed = [t for t in req.terms if t not in resolved_scan]
            if missed:
                unresolved[RagResults.SCAN] = missed
        else:
            resolved_terms = set(rag_results.get(req.field.value, {}).keys())
            missed = [t for t in req.terms if t not in resolved_terms]
            if missed:
                unresolved[req.field.value] = missed

    rag = RagResults(codes=rag_results, scores=rag_scores, unresolved=unresolved,
                     db_misses=db_miss_terms)
    return finished(augment_with_rag(checked, rag, available_columns=available_columns,
                                     topics=topics))
