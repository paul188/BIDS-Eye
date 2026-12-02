"""The planning model is told what a shorthand stands for; it does not guess.

"Dataset with epilepsy patients and APT": the summary said "Arterial Perfusion
Tagging" (live, 2026-11-23). The listings (value_mappings.yaml,
backend/vocabulary/shorthands.yaml) go to the model with the question.
"""

from __future__ import annotations

import json

from preprocess import intent, prompt_context


def test_the_shorthands_of_a_question_with_their_listed_meanings() -> None:
    assert prompt_context.listed_shorthands("Dataset with epilepsy patients and APT") == {
        "APT": ["amide proton transfer imaging (APT) (scan type)"]}
    # "XQZ" and "GB" are in no listing: left to the model as before.
    assert prompt_context.listed_shorthands("ERP in XQZ patients under 10 GB") == {
        "ERP": ["event-related potential"]}
    # The plain scan abbreviations are left to the model.
    assert prompt_context.listed_shorthands("resting-state fMRI and EEG, MRI at 3T") == {}
    # Capitals for emphasis are not a shorthand; neither is a plain question.
    assert prompt_context.listed_shorthands("epilepsy ONLY postictal") == {}
    assert prompt_context.listed_shorthands("scans BEFORE and AFTER treatment, OTHER tasks") == {}
    # A stop word is a shorthand where shorthands.yaml lists it, and only in capitals.
    assert prompt_context.listed_shorthands("EEG in children with ALL") == {
        "ALL": ["Brocanto language task (task)", "acute lymphoblastic leukemia",
                "acute lymphoblastic leukaemia"]}
    assert prompt_context.listed_shorthands("EEG in all children") == {}
    assert prompt_context.listed_shorthands("datasets of people listening to music") == {}


def test_the_prompt_carries_them_only_when_there_are_some(monkeypatch) -> None:
    prompts = []

    def fake_call(prompt, **kwargs):
        prompts.append(prompt)
        return json.dumps({"natural_language_summary": "s"})

    monkeypatch.setattr(intent, "llm_generate", fake_call)
    intent.create_query_plan("20 patients with TLE")
    intent.create_query_plan("datasets of people listening to music")
    assert '"shorthands": {"TLE": ["temporal lobe epilepsy (diagnosis)"]}' in prompts[0]
    assert "## Shorthands" in prompts[0] and "Do not expand it or pick one meaning" in prompts[0]
    assert "horthands" not in prompts[1]
