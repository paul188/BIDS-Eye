"""'Alzheimer's or related diseases' through the pipeline (llm/preprocess/resolve/related.py).

The planner model is replaced by the plan it wrote live on 2026-12-02 (its
terms, as far as the saved SQL shows them); retriever and vocabulary are real.
"""
from __future__ import annotations

import re
from typing import Any, Dict

import pytest

from vocabulary.lookup import retriever
from preprocess import pipeline
from preprocess.plan import ParticipantAttribute, PlanAnswer
from preprocess.resolve.related import RELATED_SCORE, rewrite_relation_words, widen_related

DEMENTIAS = {"alzheimers_disease", "frontotemporal_dementia", "mild_cognitive_impairment",
             "parkinsons_disease_mci"}


def _plan(**fields: Any) -> PlanAnswer:
    return PlanAnswer(natural_language_summary="test", **fields)


def _alzheimers_or_related(terms: list, description: str = "") -> PlanAnswer:
    return _plan(
        groups=[{"group_name": "patients",
                 "criteria": [{"attribute": "diagnosis", "terms": terms}]}],
        description_search=description or None,
        description_alternatives=["dementia", "neurodegeneration"] if description else [],
    )


# ── The plan ──────────────────────────────────────────────────────────────────

def test_related_words_leave_the_plan() -> None:
    plan = _alzheimers_or_related(["Alzheimer's disease", "related dementias"],
                                  "Alzheimer's disease or related diseases")
    plan, widen = rewrite_relation_words(plan)
    assert plan.groups[0].terms(ParticipantAttribute.DIAGNOSIS) == ["Alzheimer's disease", "dementias"]
    assert widen == {"Alzheimer's disease"}
    # What is left of the text only repeats the diagnosis: it goes, or it
    # would drop the datasets that have only a related disease.
    assert plan.description_search is None
    assert plan.description_alternatives == []


def test_other_text_stays() -> None:
    plan = _alzheimers_or_related(["alzheimers", "related diseases"],
                                  "sleep or related topics")
    plan, widen = rewrite_relation_words(plan)
    assert widen == {"alzheimers"}
    assert plan.groups[0].terms(ParticipantAttribute.DIAGNOSIS) == ["alzheimers"]
    assert plan.description_search == "sleep"


def test_a_group_of_only_related_diseases_widens_the_group_before() -> None:
    plan = _plan(group_operator="OR", groups=[
        {"group_name": "a", "criteria": [{"attribute": "diagnosis", "terms": ["ALS"]}]},
        {"group_name": "b", "criteria": [{"attribute": "diagnosis", "terms": ["related diseases"]}]},
    ])
    plan, widen = rewrite_relation_words(plan)
    assert widen == {"ALS"}
    assert [g.group_name for g in plan.groups] == ["a"]


def test_scan_terms_and_names() -> None:
    plan = _plan(scan_requirements=[{"scan_terms": ["n-back and similar tasks"]}],
                 institution_terms=["Stanford and related institutions"])
    plan, widen = rewrite_relation_words(plan)
    assert widen == {"n-back"}
    assert plan.scan_requirements[0].scan_terms == ["n-back"]
    assert plan.institution_terms == ["Stanford"]


def test_plan_without_relation_words_is_unchanged() -> None:
    plan = _alzheimers_or_related(["alzheimers"], "event-related potentials")
    before = plan.model_dump()
    after, widen = rewrite_relation_words(plan)
    assert widen == set()
    assert after.model_dump() == before


def test_widen_adds_relatives_after_the_named_codes() -> None:
    results: Dict[str, Dict[str, list]] = {"diagnosis": {"alzheimers": ["alzheimers_disease"]}}
    scores: Dict[str, Dict[str, float]] = {"diagnosis": {"alzheimers_disease": 1.0}}
    widen_related(results, scores, {"alzheimers"})
    codes = results["diagnosis"]["alzheimers"]
    assert codes[0] == "alzheimers_disease" and set(codes) == DEMENTIAS
    assert scores["diagnosis"]["frontotemporal_dementia"] == RELATED_SCORE
    assert scores["diagnosis"]["alzheimers_disease"] == 1.0


# ── The whole pipeline ────────────────────────────────────────────────────────

@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(retriever, "_embedding_fallback_scored", lambda field, term: [])
    # No database: nothing to count the description words against.
    check = pipeline.check_plan
    monkeypatch.setattr(pipeline, "check_plan", lambda plan, *a, **k: check(plan, None))

    def _run(plan: PlanAnswer):
        monkeypatch.setattr(pipeline, "plan_with_kept_forms", lambda *a, **k: (plan, []))
        monkeypatch.setattr(pipeline.StemCollisions, "look_up", classmethod(lambda cls, q: cls()))
        monkeypatch.setattr(pipeline, "resolve_topics", lambda *a, **k: [])
        index = retriever.Path(retriever._THIS_DIR / "name_index.json")
        return pipeline.run_pipeline("alzheimers or related diseases",
                                     retriever.MetadataRetriever(index))
    return _run


def test_pipeline_alzheimers_or_related_diseases(run) -> None:
    augmented = run(_alzheimers_or_related(["alzheimers", "related diseases"],
                                           "Alzheimer's disease or related diseases"))
    question = augmented.augmented_question
    codes = {f.code for f in augmented.scored_filters if f.field == "diagnosis"}
    assert codes == DEMENTIAS
    assert not re.search(r"\brelated\b", question, re.IGNORECASE)
    assert "dataset text:" not in question
