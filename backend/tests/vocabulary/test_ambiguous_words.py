"""Words with several senses in dataset texts (vocabulary/ambiguous_words.py)."""

from __future__ import annotations

import ambiguous_words
import text_terms
from services.fulltext import tsquery
from llm.preprocess.prompt_context import planner_input


def _phrases(terms):
    return {" ".join("-".join(word) for word in term) for term in terms}


def test_the_listing_knows_the_senses_of_bipolar():
    entry = ambiguous_words.lookup("Bipolar")
    assert entry is not None
    assert {"bipolar_disorder", "bipolar_recording"} <= {sense.name for sense in entry.senses}
    assert entry.listed_sense("diagnosis", "bipolar_disorder").name == "bipolar_disorder"
    assert entry.picked(["montage"]).name == "bipolar_recording"
    assert entry.picked(["syndrome"]).name == "bipolar_disorder"
    assert entry.picked(["data"]) is None


def test_a_loose_term_cut_down_to_bipolar_searches_the_disorder_phrases():
    # "bipolar syndrome": "syndrome" is the rarer word but says nothing, so the
    # core was "bipolar", mostly a bipolar EOG channel (gold qf01, 2026-12-06).
    term = text_terms.split_words("bipolar syndrome")
    phrases = _phrases(tsquery.sense_terms(term, [["bipolar"]]))
    assert "bipolar-disorder" in phrases
    assert "bipolar" not in phrases and not any("montage" in p for p in phrases)
    # No word picks a sense: the core stays.
    assert tsquery.sense_terms(text_terms.split_words("bipolar data"), [["bipolar"]]) is None


def test_a_diagnosis_is_not_searched_by_an_ambiguous_word_alone():
    alternatives = text_terms.diagnosis_alternatives(
        {"manic-depressive illness": ["bipolar_disorder"]},
        lookup=lambda code: [("bipolar disorder", 1), ("bipolar", 1), ("manic depression", 0)])
    assert "bipolar" not in alternatives
    assert {"bipolar disorder", "bipolar-disorder"} & set(alternatives)
    assert "manic depression" in alternatives
    assert "bipolar-patients" in alternatives


def test_the_planning_prompt_gets_the_senses_when_switched_on(monkeypatch):
    from config.settings import settings_obj
    assert planner_input("EEG of bipolar patients").fields.get("ambiguous_words") is None
    monkeypatch.setattr(settings_obj, "AMBIGUOUS_WORDS_PROMPT", True)
    extra = planner_input("EEG of bipolar patients")
    assert any("bipolar" in line and "montage" in line for line in extra.fields["ambiguous_words"])
    assert planner_input("EEG of schizophrenia patients").fields.get("ambiguous_words") is None


def test_the_users_own_word_stays():
    alternatives = text_terms.diagnosis_alternatives(
        {"depression": ["depression"]}, lookup=lambda code: [("depression", 1)])
    assert alternatives[0] == "depression"


def test_the_unsure_tier_does_not_weaken_to_an_ambiguous_word_alone(monkeypatch):
    from services.fulltext import word_frequencies
    from services.uncertain.text import relax_tsquery
    monkeypatch.setattr(word_frequencies, "_lookup_counts", lambda parts: [5 for _ in parts])
    relaxed = relax_tsquery("bipolar:AB & syndrome:AB")
    assert relaxed is not None and "bipolar <-> disorder" in relaxed
    assert "montage" not in relaxed and relaxed.strip("() ") != "bipolar"
