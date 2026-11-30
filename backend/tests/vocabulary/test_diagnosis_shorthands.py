"""The diagnoses a shorthand stands for (backend/vocabulary/diagnosis_shorthands.yaml).

Before the list, a shorthand of a MeSH disease ("PSP") resolved to nothing
(MeSH rarely lists them), "CD" to ALS through one dataset's raw code, "CP"
only to prosopagnosia and "SZ" only to a seizure task (2026-11-30).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

import reference_vocabulary
import retriever
import shorthands
import text_terms
from preprocess import ParticipantGroup, QueryPlan, RAGField, ResolvedTerms
from services.translate import participant_query_compiler as pqc
from yaml_to_llamaindex import looks_like_shorthand

with open(shorthands._DIAGNOSIS_PATH, encoding="utf-8") as fh:
    LISTING = yaml.safe_load(fh)
with open(Path(shorthands.__file__).with_name("value_mappings.yaml"), encoding="utf-8") as fh:
    CURATED = yaml.safe_load(fh)["diagnosis"]


def _name(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


CURATED_NAMES = {_name(entry.get("label") or code) for code, entry in CURATED.items()}


@pytest.mark.parametrize("shorthand", sorted(LISTING))
def test_each_shorthand_is_typed_with_capitals_and_is_not_a_word_the_search_drops(shorthand: str) -> None:
    # Only a term with two capitals is looked up ("hd" is not "HD").
    assert looks_like_shorthand(shorthand)
    assert shorthand.lower() not in text_terms.POSTGRES_STOPWORDS


@pytest.mark.parametrize("shorthand", sorted(LISTING))
def test_each_code_exists_and_a_curated_one_comes_first(shorthand: str) -> None:
    for code in LISTING[shorthand]:
        if code in CURATED:
            continue
        found = reference_vocabulary.entry("diagnosis", code)
        assert found, f"{shorthand}: {code} is in neither vocabulary"
        # The curated vocabulary decides first: no reference code for a
        # disease it has under its own code.
        assert _name(found["label"]) not in CURATED_NAMES, f"{shorthand}: use the curated code for {code}"


def test_the_listed_shorthands_resolve_to_every_meaning() -> None:
    assert retriever._match_shorthand("diagnosis", "PSP") == [("progressive_supranuclear_palsy", 1.0)]
    assert retriever._match_shorthand("diagnosis", "CP") == [("cerebral_palsy", 0.5), ("prosopagnosia", 0.5)]
    assert retriever._match_shorthand("diagnosis", "CD") == [("conduct_disorder", 1.0)]
    assert retriever.shorthand_meanings("SZ") == ["schizophrenia (diagnosis)", "epileptic seizure (task)"]
    assert retriever.shorthand_meanings("CP") == ["cerebral palsy (diagnosis)",
                                                  "developmental prosopagnosia (diagnosis)"]
    # In small letters it is not looked up.
    assert retriever._listed_diagnoses("psp") == []


def test_shorthands_that_usually_mean_something_else_are_not_listed() -> None:
    # The planner is told what a listed shorthand stands for; these would move
    # a question about the brain or the recording to the diagnoses.
    for other in ("SMA", "FA", "ET", "SE", "HD", "ID", "CBD", "VS", "CH", "PCS"):
        assert other not in LISTING
        assert shorthands.diagnosis_codes(other) == []


def _condition(term: str) -> str:
    codes = [code for code, _ in retriever._match_shorthand("diagnosis", term)]
    plan = QueryPlan(natural_language_summary="demo",
                     groups=[ParticipantGroup(group_name="g", diagnosis_terms=[term])])
    sql = pqc.compile_plan(plan, [ResolvedTerms(field=RAGField.DIAGNOSIS, term_to_codes={term: codes})]).sql
    assert sql is not None
    return sql


def test_a_shorthand_is_a_name_of_its_diagnosis_not_a_word_the_text_must_hold() -> None:
    sql = _condition("PSP")
    assert "p_cohort.diagnosis IN ('progressive_supranuclear_palsy')" in sql
    assert "progressive supranuclear palsy" in sql
    # The letters were required in the dataset text: a README that says
    # "progressive supranuclear palsy" only did not answer "PSP".
    assert "text_match('psp')" not in sql


def test_a_shorthand_that_is_a_word_is_not_searched_as_that_word() -> None:
    sql = _condition("SAD")
    assert "social phobia" in sql and "seasonal affective disorder" in sql
    assert "'sad" not in sql and "| sad |" not in sql
