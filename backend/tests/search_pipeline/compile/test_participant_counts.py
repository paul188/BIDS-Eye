""""At least 40 participants over 50": the count and the age hold for the same
participants (backend/vocabulary/conditions/cohort_count.py, llm/preprocess/resolve/cohorts.py).

Before 2026-12-04 the count was the dataset's subject count and the age any
one participant's: "at least 40 patients over 50" gave 129 datasets, of
which about 8 had 40 patients over 50.
"""

from __future__ import annotations

import pytest

from preprocess import ParticipantGroup, PlanAnswer
from preprocess.resolve.augment import _build_augmented_question, _build_filters
from search_pipeline.compile import participant_query_compiler as pqc
from services.schema.fields import CatalogueField

PATIENT_CODES = ["parkinsons_disease", "alzheimers_disease", "schizophrenia"]
PATIENTS = {CatalogueField.DIAGNOSIS: {"patients": PATIENT_CODES}}
PD = {CatalogueField.DIAGNOSIS: {"Parkinson's disease": ["parkinsons_disease"]}}


def _group(minimum=None, diagnosis=(), low=None, high=None, low_out=False, high_out=False, sex=(),
           quantifier="some"):
    criteria = []
    if diagnosis:
        criteria.append({"attribute": "diagnosis", "terms": list(diagnosis)})
    if sex:
        criteria.append({"attribute": "sex", "terms": list(sex)})
    if low is not None or high is not None:
        criteria.append({"attribute": "age", "min": low, "max": high,
                         "min_exclusive": low_out, "max_exclusive": high_out})
    return ParticipantGroup(group_name="group", quantifier=quantifier, criteria=criteria, min_subjects=minimum)


def _compiled(group, resolved=None):
    plan = PlanAnswer(natural_language_summary="Summary.", groups=[group])
    augmented = _build_augmented_question(plan, resolved or {}, available_columns={"species"}).text
    compiled = pqc.compile_plan(
        plan, resolved or {}, _build_filters(plan, resolved or {}, available_columns={"species"}))
    return augmented, compiled


def test_participants_over_50_are_counted_together():
    augmented, compiled = _compiled(_group(40, low=50, low_out=True))
    assert "participants_with('age above 50') >= 40" in augmented
    # No separate "some participant is over 50", no count of all subjects.
    assert "participant age:" not in augmented
    assert "COUNT(DISTINCT o.subject)" not in augmented
    assert compiled.sql is not None, compiled.reason
    assert "participants_with('age above 50') >= 40" in compiled.sql


def test_at_least_50_keeps_50():
    augmented, _ = _compiled(_group(5, low=50))
    assert "participants_with('age at_least 50') >= 5" in augmented


def test_patients_over_50_count_any_diagnosis_and_the_age():
    augmented, compiled = _compiled(_group(40, ["patients"], low=50, low_out=True), PATIENTS)
    assert ("participants_with('diagnosis parkinsons_disease,alzheimers_disease,schizophrenia; "
            "age above 50') >= 40") in augmented
    assert compiled.sql is not None, compiled.reason


def test_parkinsons_patients_over_50_who_are_women():
    augmented, compiled = _compiled(_group(40, ["Parkinson's disease"], low=50, low_out=True, sex=["women"]), PD)
    assert "participants_with('diagnosis parkinsons_disease; age above 50; sex female') >= 40" in augmented
    assert "participant sex" not in augmented and "participant age" not in augmented
    # Women are people: the species is human, as for a "participant sex" line.
    assert "  species (complete" in augmented
    assert compiled.sql is not None, compiled.reason


def test_a_bare_count_is_still_the_size_of_the_dataset():
    plan = PlanAnswer(natural_language_summary="Summary.", groups=[_group(50)], description_search="memory")
    augmented = _build_augmented_question(plan, {}).text
    assert "HAVING COUNT(DISTINCT o.subject) >= 50" in augmented
    assert "participants_with" not in augmented


@pytest.mark.parametrize("low_out, op", [(True, ">"), (False, ">=")])
def test_without_a_count_over_leaves_the_bound_out(low_out, op):
    augmented, _ = _compiled(_group(low=50, low_out=low_out))
    line = next(ln for ln in augmented.splitlines() if ln.startswith("  participant age:"))
    assert f"p2.age {op} 50" in line and f"d.age_max {op} 50" in line


def test_every_participant_aged_20_to_30():
    augmented, _ = _compiled(_group(low=20, high=30, quantifier="all"))
    line = next(ln for ln in augmented.splitlines() if ln.startswith("  participant age:"))
    assert "p3.age < 20 OR p3.age > 30" in line
