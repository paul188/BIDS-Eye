"""'spine in humans' through the plan step (llm/preprocess/understand/describing.py).

The plans are the ones the planner wrote live (2026-12-03 and 2026-12-05).
"""
from __future__ import annotations

from typing import Any

from preprocess.understand.describing import drop_describing_words
from preprocess.plan import PlanAnswer


def _plan(**fields: Any) -> PlanAnswer:
    return PlanAnswer(natural_language_summary="test", **fields)


def test_in_vivo_text_goes() -> None:
    # "Cervical cord MRI in-vivo human" (2026-12-05).
    plan = _plan(scan_requirements=[{"scan_terms": ["spine", "MRI"]}],
                 description_search="in vivo", description_alternatives=["in-vivo", "living"],
                 species=["human"])
    plan = drop_describing_words(plan)
    assert plan.description_search is None
    assert plan.description_alternatives == []
    assert plan.scan_requirements[0].scan_terms == ["spine", "MRI"]


def test_text_that_repeats_a_scan_term_goes() -> None:
    plan = _plan(scan_requirements=[{"scan_terms": ["spine"]}], description_search="human spine",
                 description_alternatives=["spine"])
    plan = drop_describing_words(plan)
    assert plan.description_search is None
    assert plan.species == ["human"]


def test_text_left_is_searched() -> None:
    plan = _plan(description_search="human spine", description_alternatives=["spinal cord"])
    plan = drop_describing_words(plan)
    assert plan.description_search == "spine"
    assert plan.description_alternatives == ["spinal cord"]
    assert plan.species == ["human"]


def test_named_animal_species_stays() -> None:
    plan = _plan(description_search="human faces", species=["primate"])
    plan = drop_describing_words(plan)
    assert plan.description_search == "faces"
    assert plan.species == ["primate"]


def test_scan_term_and_its_alternatives_follow() -> None:
    plan = _plan(scan_requirements=[{"scan_terms": ["spinal cord in vivo", "MRI"]}],
                 scan_term_alternatives=[{"term": "spinal cord in vivo",
                                          "alternatives": ["cervical cord", "in vivo spine"]}])
    plan = drop_describing_words(plan)
    assert plan.scan_requirements[0].scan_terms == ["spinal cord", "MRI"]
    assert plan.scan_term_alternatives[0].term == "spinal cord"
    assert plan.scan_term_alternatives[0].alternatives == ["cervical cord", "spine"]


def test_plan_without_describing_words_is_unchanged() -> None:
    plan = _plan(scan_requirements=[{"scan_terms": ["EEG"]}], description_search="living alone")
    before = plan.model_dump()
    plan = drop_describing_words(plan)
    assert plan.model_dump() == before


# ── A plan that limits only the species (llm/preprocess/pipeline.py) ─────────

def test_species_only_plan_is_planned_without_describing_words(monkeypatch) -> None:
    # The planner kept species human and dropped the spine on every try (2026-12-05).
    from preprocess import pipeline
    asked = []

    def planner(query, stems=None):
        asked.append(query)
        if "humans" in query:
            return _plan(species=["human"])
        return _plan(description_search="spine")

    monkeypatch.setattr(pipeline, "plan_with_kept_forms", lambda q, stems=None: (planner(q), []))
    plan, _ = pipeline._plan("Datasets about the spinal cord in alive humans", pipeline.StemCollisions())
    assert asked == ["Datasets about the spinal cord in alive humans",
                     "Datasets about the spinal cord"]
    assert plan.description_search == "spine"
    assert plan.species == ["human"]


def test_plan_with_a_subject_is_asked_once(monkeypatch) -> None:
    from preprocess import pipeline
    asked = []

    def planner(query, stems=None):
        asked.append(query)
        return _plan(species=["human"], scan_requirements=[{"scan_terms": ["fMRI"]}])

    monkeypatch.setattr(pipeline, "plan_with_kept_forms", lambda q, stems=None: (planner(q), []))
    pipeline._plan("human fMRI", pipeline.StemCollisions())
    assert asked == ["human fMRI"]


def test_species_alone_stays_when_nothing_else_is_named(monkeypatch) -> None:
    from preprocess import pipeline

    def planner(query, stems=None):
        return _plan(species=["human"]) if "human" in query else _plan()

    monkeypatch.setattr(pipeline, "plan_with_kept_forms", lambda q, stems=None: (planner(q), []))
    assert pipeline._plan("human datasets", pipeline.StemCollisions())[0].species == ["human"]


def test_the_second_plan_brings_its_own_kept_forms(monkeypatch) -> None:
    from preprocess import pipeline

    def planner(query, stems=None):
        if "humans" in query:
            return _plan(species=["human"]), [("spinal", ["spinal", "spine"])]
        return _plan(description_search="spine"), [("spinal", ["spinal"])]

    monkeypatch.setattr(pipeline, "plan_with_kept_forms", planner)
    _, kept_forms = pipeline._plan("Datasets about the spinal cord in alive humans", pipeline.StemCollisions())
    assert kept_forms == [("spinal", ["spinal"])]
