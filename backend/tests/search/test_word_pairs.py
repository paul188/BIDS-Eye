"""The words of one term are searched close together (backend/llm/preprocess/word_pairs.py).

"auditory hallucinations" searched both words anywhere in a dataset's text, so
an auditory task whose README rules out hallucinations matched (2026-12-02).
"""

from __future__ import annotations

from typing import List, Tuple

import pytest

import preprocess as pp
import text_formula as tf
from preprocess import word_pairs


def _groups(text: str) -> List[Tuple[str, bool]]:
    return [(g.text, g.together) for g in word_pairs.word_groups(text)]


needs_tagger = pytest.mark.skipif(not word_pairs.load_tagger(), reason="spaCy model not installed")


# ── Which words form one term ────────────────────────────────────────────────

@needs_tagger
@pytest.mark.parametrize("text, groups", [
    # An adjective and the noun after it.
    ("auditory hallucinations", [("auditory hallucinations", True)]),
    ("emotional faces fMRI", [("emotional faces", True), ("fMRI", False)]),
    ("auditory hallucinations schizophrenia",
     [("auditory hallucinations", True), ("schizophrenia", False)]),
    # An adjective before a listed term joins it.
    ("visual working memory children", [("visual working memory", True), ("children", False)]),
    # Of a run of adjectives only the last binds.
    ("structural functional connectivity", [("structural", False), ("functional connectivity", True)]),
    # Adjectives with a noun's tag but an adjective's ending are adjectives.
    ("structural functional", [("structural functional", False)]),
    # How much or which is no term.
    ("many subjects", [("many subjects", False)]),
    ("large naturalistic dataset", [("large", False), ("naturalistic dataset", True)]),
])
def test_an_adjective_binds_to_its_noun(text, groups) -> None:
    assert _groups(text) == groups


@pytest.mark.parametrize("text, groups", [
    # Nouns side by side: a term only when the vocabulary lists it.
    ("sleep deprivation", [("sleep deprivation", True)]),
    ("eye tracking", [("eye tracking", True)]),
    ("EEG fMRI memory", [("EEG fMRI memory", False)]),
    ("tinnitus", [("tinnitus", False)]),
])
def test_nouns_pair_only_as_a_listed_term(monkeypatch, text, groups) -> None:
    # Without the tagger only the vocabulary decides.
    monkeypatch.setattr(word_pairs, "_tags", lambda words: None)
    assert _groups(text) == groups


# ── The catalogue has the last word ──────────────────────────────────────────

class _Counts:
    def __init__(self, counts):
        self.counts = counts
        self.asked = []

    def count_matches(self, alternatives, mode):
        self.asked.append((list(alternatives), mode))
        return [self.counts.get(a) for a in alternatives]


def test_a_pair_no_dataset_writes_close_together_stays_words_anywhere(monkeypatch) -> None:
    counts = _Counts({"sleep deprivation": 40, "eye tracking": 1})
    monkeypatch.setattr(pp.augment._catalogue, "tsquery", lambda: counts)
    monkeypatch.setattr(word_pairs, "_tags", lambda words: None)
    parts = pp.augment._word_parts("sleep deprivation eye tracking memory")
    assert parts == [("sleep deprivation", True), ("eye tracking memory", False)]
    assert counts.asked == [(["sleep deprivation", "eye tracking"], "near")]


def test_without_counts_the_grammar_decides(monkeypatch) -> None:
    monkeypatch.setattr(pp.augment._catalogue, "tsquery", lambda: _Counts({}))
    monkeypatch.setattr(word_pairs, "_tags", lambda words: None)
    assert pp.augment._word_parts("sleep deprivation") == [("sleep deprivation", True)]


def test_an_unknown_scan_term_that_is_one_pair_is_searched_near(monkeypatch) -> None:
    monkeypatch.setattr(pp.augment._catalogue, "tsquery", lambda: _Counts({}))
    monkeypatch.setattr(word_pairs, "_tags", lambda words: None)
    assert pp.augment._unresolved_text_match("eye tracking") == "text_match('eye tracking', 'near')"
    # Anything else keeps its rarest words, as before.
    assert pp.augment._unresolved_text_match("eye tracking reading") == \
        "text_match('eye tracking reading', 'loose')"


# ── The formula ──────────────────────────────────────────────────────────────

def _split(text: str):
    return [(t, True) if t in ("auditory hallucinations", "visual hallucinations") else (t, False)
            for t in (text.replace("auditory hallucinations", "|auditory hallucinations|")
                      .replace("visual hallucinations", "|visual hallucinations|").split("|"))
            if t.strip()]


@pytest.mark.parametrize("description, sql", [
    ("auditory hallucinations", "text_match('auditory hallucinations', 'near')"),
    # A pair and another word: two conditions.
    ("auditory hallucinations schizophrenia",
     "text_match('auditory hallucinations', 'near') AND text_match('schizophrenia')"),
    # Pairs joined by OR stay one search; a single word fits either mode.
    ("auditory hallucinations or visual hallucinations or voices",
     "text_match('auditory hallucinations | visual hallucinations | voices', 'near')"),
    # A pair next to plain words of several words: separate searches.
    ("auditory hallucinations or hearing voices",
     "(text_match('auditory hallucinations', 'near') OR text_match('hearing voices'))"),
    ("memory and not auditory hallucinations",
     "text_match('memory') AND NOT text_match('auditory hallucinations', 'near')"),
])
def test_pairs_become_near_searches(description, sql) -> None:
    formula = tf.split_phrases(tf.parse_formula(description), _split)
    assert tf.compile_formula(formula) == sql


def test_other_words_stand_for_the_whole_search_with_pairs(monkeypatch) -> None:
    monkeypatch.setattr(pp.augment, "_word_parts", lambda text: [
        ("auditory hallucinations", True), ("schizophrenia", False)])
    plan = pp.QueryPlan(natural_language_summary="test",
                        description_search="auditory hallucinations schizophrenia",
                        description_alternatives=["voice hearing"])
    question = pp.augment_with_rag(plan, {}).augmented_question
    assert ("dataset text: ((text_match('auditory hallucinations', 'near') AND "
            "text_match('schizophrenia')) OR text_match('voice hearing', 'also'))") in question
