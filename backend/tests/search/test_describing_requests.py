"""'spine in humans' through the plan step (llm/preprocess/describing.py).

The plans are the ones the planner wrote live (2026-12-03 and 2026-12-05).
"""
from __future__ import annotations

from typing import Any

from preprocess.describing import drop_describing_words
from preprocess.plan import QueryPlan


def _plan(**fields: Any) -> QueryPlan:
    return QueryPlan(natural_language_summary="test", **fields)


def test_in_vivo_text_goes() -> None:
    # "Cervical cord MRI in-vivo human" (2026-12-05).
    plan = _plan(scan_requirements=[{"scan_terms": ["spine", "MRI"]}],
                 description_search="in vivo", description_alternatives=["in-vivo", "living"],
                 species=["human"])
    drop_describing_words(plan)
    assert plan.description_search is None
    assert plan.description_alternatives == []
    assert plan.scan_requirements[0].scan_terms == ["spine", "MRI"]


def test_text_that_repeats_a_scan_term_goes() -> None:
    plan = _plan(scan_requirements=[{"scan_terms": ["spine"]}], description_search="human spine",
                 description_alternatives=["spine"])
    drop_describing_words(plan)
    assert plan.description_search is None
    assert plan.species == ["human"]


def test_text_left_is_searched() -> None:
    plan = _plan(description_search="human spine", description_alternatives=["spinal cord"])
    drop_describing_words(plan)
    assert plan.description_search == "spine"
    assert plan.description_alternatives == ["spinal cord"]
    assert plan.species == ["human"]


def test_named_animal_species_stays() -> None:
    plan = _plan(description_search="human faces", species=["primate"])
    drop_describing_words(plan)
    assert plan.description_search == "faces"
    assert plan.species == ["primate"]


def test_scan_term_and_its_alternatives_follow() -> None:
    plan = _plan(scan_requirements=[{"scan_terms": ["spinal cord in vivo", "MRI"]}],
                 scan_term_alternatives=[{"term": "spinal cord in vivo",
                                          "alternatives": ["cervical cord", "in vivo spine"]}])
    drop_describing_words(plan)
    assert plan.scan_requirements[0].scan_terms == ["spinal cord", "MRI"]
    assert plan.scan_term_alternatives[0].term == "spinal cord"
    assert plan.scan_term_alternatives[0].alternatives == ["cervical cord", "spine"]


def test_plan_without_describing_words_is_unchanged() -> None:
    plan = _plan(scan_requirements=[{"scan_terms": ["EEG"]}], description_search="living alone")
    before = plan.model_dump()
    drop_describing_words(plan)
    assert plan.model_dump() == before
