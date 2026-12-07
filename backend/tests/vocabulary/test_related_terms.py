"""Relation words ("related", "similar", "and the like") are no search words (related_terms.py).

Live 2026-12-02: "alzheimers or related diseases" returned 24 datasets,
plain "alzheimers" 26. The plan had the diagnosis term "related dementias",
whose word "related" became a required text word, and the text condition
"related & diseases" matched almost any README.
"""
from __future__ import annotations

import pytest

from vocabulary.concepts.related_terms import (MAX_RELATIVES, RelationSplit, relatives, rewrite_terms,
                           split_relation, strip_relation_text)


# ── Terms ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("term, lookup, widen", [
    ("alzheimers or related diseases", ["alzheimers"], ["alzheimers"]),
    ("Alzheimer's disease and related dementias", ["Alzheimer's disease", "dementias"],
     ["Alzheimer's disease"]),
    ("alzheimers and other dementias", ["alzheimers", "dementias"], ["alzheimers"]),
    ("schizophrenia, related disorders", ["schizophrenia"], ["schizophrenia"]),
    ("diseases similar to ALS", ["ALS"], ["ALS"]),
    ("tasks like the stroop", ["stroop"], ["stroop"]),
    ("n-back and similar", ["n-back"], ["n-back"]),
    ("n-back or similar tasks", ["n-back"], ["n-back"]),
    ("EEG and the like", ["EEG"], ["EEG"]),
    ("ADHD etc.", ["ADHD"], ["ADHD"]),
    ("fMRI scans of the same kind", ["fMRI scans"], ["fMRI scans"]),
    ("Parkinson-like disorders", ["Parkinson"], ["Parkinson"]),
    ("epilepsy and alike conditions", ["epilepsy"], ["epilepsy"]),
    ("depression or comparable disorders", ["depression"], ["depression"]),
    ("autism and kindred conditions", ["autism"], ["autism"]),
])
def test_named_thing_is_looked_up_and_widened(term: str, lookup: list, widen: list) -> None:
    assert split_relation(term) == RelationSplit(lookup=lookup, widen=widen)


@pytest.mark.parametrize("term", ["related diseases", "similar tasks", "other ones",
                                  "and related conditions", "related"])
def test_relation_alone_widens_the_term_before(term: str) -> None:
    assert split_relation(term) == RelationSplit(widen_previous=True)


def test_related_content_word_is_its_own_term() -> None:
    assert split_relation("related dementias") == RelationSplit(
        lookup=["dementias"], widen_previous=True)


@pytest.mark.parametrize("term", ["related to memory", "assessments related to memory",
                                  "a task related to multisensory integration"])
def test_related_to_says_what_the_data_is_about(term: str) -> None:
    # Memory tasks, not the relatives of memory (benchmark questions).
    assert split_relation(term) == RelationSplit(lookup=[term.split(" to ")[-1]])


@pytest.mark.parametrize("term, lookup, widen", [
    # Questions of the benchmark sets.
    ("ALS or related spectrum conditions", ["ALS"], ["ALS"]),
    ("Anti-saccade or other saccadic eye movement control tasks",
     ["Anti-saccade", "saccadic eye movement control tasks"], ["Anti-saccade"]),
    ("Fragile X syndrome and other genetic syndromes",
     ["Fragile X syndrome", "genetic syndromes"], ["Fragile X syndrome"]),
])
def test_benchmark_questions(term: str, lookup: list, widen: list) -> None:
    assert split_relation(term) == RelationSplit(lookup=lookup, widen=widen)


@pytest.mark.parametrize("term", [
    "alzheimers", "HIV associated dementia", "event-related potentials",
    "age-related macular degeneration", "Smith et al", "left-handed",
    "visual similarity judgement",
])
def test_no_relation_words(term: str) -> None:
    assert split_relation(term) is None


def test_rewrite_terms_widens_the_term_before() -> None:
    assert rewrite_terms(["alzheimers", "related diseases"]) == (["alzheimers"], {"alzheimers"})
    assert rewrite_terms(["related diseases"], previous="ALS") == ([], {"ALS"})
    assert rewrite_terms(["alzheimers", "related dementias"]) == (
        ["alzheimers", "dementias"], {"alzheimers"})


# ── Free text ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("Alzheimer's disease or related diseases", "Alzheimer's disease"),
    ("alzheimers and other dementias", "alzheimers and dementias"),
    ("EEG and the like, memory", "EEG, memory"),
    ("memory and related topics", "memory"),
    ("event-related potentials", "event-related potentials"),
    ("HIV associated dementia", "HIV associated dementia"),
    ("related diseases", ""),
])
def test_strip_relation_text(text: str, expected: str) -> None:
    assert strip_relation_text(text) == expected


# ── Relatives in value_mappings.yaml ──────────────────────────────────────────

def test_relatives_of_alzheimers_are_the_dementias() -> None:
    # Nearest parent: degenerative_dementia (4 codes), not neurodegenerative (11).
    assert set(relatives("diagnosis", "alzheimers_disease")) == {
        "frontotemporal_dementia", "mild_cognitive_impairment", "parkinsons_disease_mci"}


def test_relatives_of_depression_are_mood_disorders() -> None:
    assert "bipolar_disorder" in relatives("diagnosis", "depression")
    assert "schizophrenia" not in relatives("diagnosis", "depression")


def test_too_broad_a_parent_widens_nothing() -> None:
    # epilepsy's only parent is "neurological" (56 codes).
    assert relatives("diagnosis", "epilepsy") == []
    assert relatives("diagnosis", "epilepsy", limit=100)


@pytest.mark.parametrize("field, code, relative", [
    ("suffix", "fmri_bold", "bold_reference"),
    ("datatype", "intracranial_eeg", "electroencephalography"),
])
def test_every_field_with_links_has_relatives(field: str, code: str, relative: str) -> None:
    found = relatives(field, code)
    assert relative in found and code not in found and len(found) <= MAX_RELATIVES


def test_no_relatives_from_a_grandparent() -> None:
    # type_1_diabetes is alone in diabetes_spectrum; physical_health above it
    # holds overweight and fibromyalgia, which are no relatives.
    assert relatives("diagnosis", "type_1_diabetes") == []


def test_fields_without_links_and_unknown_codes() -> None:
    assert relatives("sex", "female") == []
    assert relatives("diagnosis", "no_such_code") == []


def test_psychosis_group() -> None:
    # Schizophrenia's relatives are the psychotic disorders, not every
    # psychiatric disorder (eating, anxiety, personality disorders).
    found = relatives("diagnosis", "schizophrenia")
    assert {"schizoaffective_disorder", "first_episode_psychosis",
            "clinical_high_risk_psychosis"} <= set(found)
    assert "eating_disorder" not in found and "depression" not in found


def test_task_relatives_from_the_construct_it_measures() -> None:
    # The task tree is flat (n-back sits among 31 working-memory tasks and
    # more); the Cognitive Atlas construct is narrower.
    found = relatives("task", "n_back_working_memory")
    assert found and "n_back_working_memory" not in found and len(found) <= MAX_RELATIVES
    assert relatives("task", "go_no_go_a")
