from __future__ import annotations

import json

import pytest

from services.indexing import readme_profile as rp

README = (
    "# Bipolar disorder and reward\n"
    "We recorded EEG from 30 patients with **bipolar disorder** and 30 healthy controls "
    "during a monetary incentive delay task.\n"
    "Cues were photographs of coins, shown in an event-related design.\n"
    "Exclusion criteria: history of stroke or epilepsy.\n"
    "Depressive symptoms were measured with the Beck Depression Inventory.\n"
    "EOG was recorded with bipolar electrodes."
)
SOURCE = rp.ProfileSource(accession_id="ds999999", name="Reward in BD", readme=README,
                          study_domain="Reward processing")


def _answer(**overrides):
    data = {
        "summary": "EEG study of reward anticipation in adults with bipolar disorder and healthy controls.",
        "conditions": [
            {"term": "bipolar disorder", "role": "patients",
             "evidence": "30 patients with bipolar disorder and 30 healthy controls"},
            {"term": "stroke", "role": "excluded", "evidence": "Exclusion criteria: history of stroke"},
            {"term": "depression", "role": "measured",
             "evidence": "Depressive symptoms were measured with the Beck Depression Inventory"},
            {"term": "schizophrenia", "role": "patients", "evidence": "patients with schizophrenia"},
        ],
        "species": ["Human"],
        "age_groups": ["adults", "teenagers"],
        "topics": ["reward processing", "reward processing", "mood disorders"],
        "paradigms": [{"term": "monetary incentive delay task",
                       "evidence": "during a monetary incentive delay task"}],
        "stimulus": [{"code": "natural_photographs", "evidence": "Cues were photographs of coins"},
                     {"code": "natural_photographs", "evidence": "photographs"},
                     {"code": "faces", "evidence": "pictures of faces"},
                     {"code": "holograms", "evidence": "Cues were photographs of coins"}],
        "design": [{"code": "event_related", "evidence": "shown in an event-related design"}],
    }
    data.update(overrides)
    return json.dumps(data)


def test_quotes_are_checked_against_the_text_the_model_read() -> None:
    text = SOURCE.text()
    assert rp.quote_in_source("30 patients with bipolar disorder", text)      # markdown ignored
    assert rp.quote_in_source("30 PATIENTS with  bipolar\ndisorder", text)    # case and spacing
    assert rp.quote_in_source("We recorded EEG ... during a monetary incentive delay task", text)
    assert not rp.quote_in_source("patients with schizophrenia", text)
    assert not rp.quote_in_source("EEG", text)                                # too short to mean anything


def test_parse_keeps_roles_and_uses_only_verified_studied_conditions() -> None:
    profile = rp.parse_response(_answer(), SOURCE)
    roles = {(f.term, f.role, f.verified) for f in profile.facts if f.kind == "condition"}
    assert ("bipolar disorder", "patients", True) in roles
    assert ("stroke", "excluded", True) in roles
    # Invented quote: kept for review, never used for search.
    assert ("schizophrenia", "patients", False) in roles
    assert profile.studied_conditions == ["bipolar disorder"]
    assert rp.studied_conditions_text(profile) == "bipolar disorder"
    assert profile.age_groups == ["adults"]          # unknown group dropped
    assert profile.species == ["human"]
    assert profile.topics == ["reward processing", "mood disorders"]

    text = profile.profile_text()
    assert text.startswith("EEG study of reward anticipation")
    assert "Paradigms: monetary incentive delay task" in text
    assert "Conditions studied: bipolar disorder" in text
    assert "stroke" not in text and "schizophrenia" not in text
    # Coded facts: named by their label; an unverified one stays out of the text.
    assert "Stimuli: natural photographs\n" in text + "\n"
    assert "Design: event-related design" in text
    assert "faces" not in text


def test_stimulus_and_design_are_codes_of_the_vocabulary() -> None:
    profile = rp.parse_response(_answer(), SOURCE)
    coded = {(f.kind, f.codes[0][0], f.verified) for f in profile.facts
             if f.kind in rp.CODED_KINDS}
    # One fact per code, the first quote; an unknown code is dropped.
    assert coded == {("stimulus", "natural_photographs", True), ("stimulus", "faces", False),
                     ("design", "event_related", True)}
    schema = rp.response_schema()
    assert "natural_photographs" in schema["properties"]["stimulus"]["items"]["properties"]["code"]["enum"]
    assert {"stimulus", "design"} <= set(schema["required"])
    prompt = rp.build_prompt(SOURCE)
    assert "rest_before_and_after_task: " in prompt and "{coded}" not in prompt


def test_a_fact_keeps_the_codes_its_term_names() -> None:
    paths = {"epilepsy": ["epilepsy"], "west_syndrome": ["west_syndrome", "epilepsy"],
             "focal_epilepsy": ["focal_epilepsy", "epilepsy"], "migraine": ["migraine"]}
    path_of = lambda code: paths.get(code, [code])  # noqa: E731
    # Narrower codes of a matched code go; so do weak matches.
    assert rp.own_codes([("epilepsy", 1.0), ("west_syndrome", 1.0), ("focal_epilepsy", 1.0),
                         ("migraine", 0.9)], path_of) == [("epilepsy", 1.0)]
    # A term that reads as many concepts names none.
    assert rp.own_codes([(f"task_{n}", 1.0) for n in range(rp.OWN_CODES_MAX + 1)], path_of) == []


def test_parse_rejects_unusable_answers_and_drops_unknown_roles() -> None:
    with pytest.raises(ValueError):
        rp.parse_response("Sure! Here is the profile.", SOURCE)
    with pytest.raises(ValueError):
        rp.parse_response("[]", SOURCE)
    answer = _answer(conditions=[{"term": "x", "role": "nonsense", "evidence": ""}])
    profile = rp.parse_response(answer, SOURCE)
    assert [f for f in profile.facts if f.kind == "condition"] == []


def test_codes_and_rows_for_the_facts_table() -> None:
    profile = rp.parse_response(_answer(), SOURCE)
    asked = []

    def diagnosis(term):
        asked.append(("diagnosis", term))
        return [("bipolar_disorder", 0.97), ("bipolar_i_disorder", 0.9)]

    def task(term):
        asked.append(("task", term))
        return [("monetary_incentive_delay", 1.0)]

    rp.attach_codes(profile, {rp.FactKind.CONDITION: diagnosis, rp.FactKind.PARADIGM: task})
    # Only verified studied conditions and verified paradigms are looked up.
    assert asked == [("diagnosis", "bipolar disorder"), ("task", "monetary incentive delay task")]
    rows = rp.fact_rows(profile)
    bipolar = [r for r in rows if r["term"] == "bipolar disorder"]
    assert [r["code"] for r in bipolar] == ["bipolar_disorder", "bipolar_i_disorder"]
    assert all(r["verified"] for r in bipolar)
    assert any(r["term"] == "stroke" and r["code"] is None and r["role"] == "excluded" for r in rows)
    assert {"kind": "paradigm", "code": "monetary_incentive_delay"}.items() <= next(
        r for r in rows if r["kind"] == "paradigm").items()
    assert {"kind": "stimulus", "term": "natural photographs", "code": "natural_photographs",
            "score": 1.0}.items() <= next(r for r in rows if r["kind"] == "stimulus").items()

    meta = rp.meta_record(profile, SOURCE, "gemini-test", "2026-11-13T00:00:00Z")
    assert meta["source_hash"] == SOURCE.source_hash()
    assert meta["unverified_facts"] == 2


def test_only_changed_or_missing_profiles_are_redone() -> None:
    row = {"id": "a", "accession_id": "ds999999", "name": "Reward in BD", "readme_text": README,
           "study_domain": "Reward processing", "llm_profile_meta": None}
    assert len(rp.sources_needing_work([row])) == 1
    row["llm_profile_meta"] = json.dumps({"source_hash": SOURCE.source_hash()})
    assert rp.sources_needing_work([row]) == []
    assert len(rp.sources_needing_work([row], force=True)) == 1
    row["readme_text"] = README + "\nUpdated."
    assert len(rp.sources_needing_work([row])) == 1


def test_long_readmes_are_cut_before_they_reach_the_model() -> None:
    source = rp.ProfileSource(accession_id="x", name="x", readme="word " * 10_000)
    assert len(source.text()) < rp.MAX_README_CHARS + 500
    assert "[README truncated]" in rp.build_prompt(source)
