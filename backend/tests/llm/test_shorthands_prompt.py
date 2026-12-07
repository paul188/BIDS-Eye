"""The planning model is told what a shorthand stands for; it does not guess.

"Dataset with epilepsy patients and APT": the summary said "Arterial Perfusion
Tagging" (live, 2026-11-23). The listings (value_mappings.yaml,
backend/vocabulary/lists/shorthands.yaml) go to the model with the question.
"""

from __future__ import annotations

import json

from preprocess.understand import initial_plan, query_string_processing


def test_the_shorthands_of_a_question_with_their_listed_meanings() -> None:
    assert query_string_processing.Shorthands.of("Dataset with epilepsy patients and APT").meanings == {
        "APT": ["amide proton transfer imaging (APT) (scan type)"]}
    # "XQZ" and "GB" are in no listing: left to the model as before.
    assert query_string_processing.Shorthands.of("ERP in XQZ patients under 10 GB").meanings == {
        "ERP": ["event-related potential"]}
    # The plain scan abbreviations are left to the model.
    assert query_string_processing.Shorthands.of("resting-state fMRI and EEG, MRI at 3T").meanings == {}
    # Capitals for emphasis are not a shorthand; neither is a plain question.
    assert query_string_processing.Shorthands.of("epilepsy ONLY postictal").meanings == {}
    assert query_string_processing.Shorthands.of("datasets of people listening to music").meanings == {}


def test_the_prompt_carries_them_only_when_there_are_some(monkeypatch) -> None:
    prompts = []

    def fake_call(prompt, **kwargs):
        prompts.append(prompt)
        return json.dumps({"natural_language_summary": "s"})

    monkeypatch.setattr(initial_plan, "llm_generate", fake_call)
    initial_plan.create_query_plan("20 patients with TLE")
    initial_plan.create_query_plan("datasets of people listening to music")
    assert '"shorthands": {"TLE": ["temporal lobe epilepsy (diagnosis)"]}' in prompts[0]
    assert "## Shorthands" in prompts[0] and "Do not expand it or pick one meaning" in prompts[0]
    assert "horthands" not in prompts[1]
