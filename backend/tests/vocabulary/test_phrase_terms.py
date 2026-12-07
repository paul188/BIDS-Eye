"""A listed multi-word term is searched as one word whose parts stand side by
side (lists/phrase_terms.yaml, text_terms.split_words)."""

from __future__ import annotations

import pytest

from vocabulary.text_search import phrase_terms
from vocabulary.text_search import text_terms
from services.fulltext import tsquery

LISTED = frozenset({
    ("phase", "encoding"), ("opposite", "phase", "encoding"), ("theory", "of", "mind"),
    ("field", "maps"), ("resting", "state", "fmri"), ("sleep", "eeg"),
})
CLOSED = frozenset({("phase", "encoding")})


@pytest.fixture
def listed(monkeypatch):
    monkeypatch.setattr(phrase_terms, "listed", lambda: LISTED)
    monkeypatch.setattr(phrase_terms, "closed", lambda: CLOSED)
    monkeypatch.setattr(phrase_terms, "longest", lambda: max(len(p) for p in LISTED))


def test_a_listed_phrase_is_one_word(listed) -> None:
    assert text_terms.split_words("diffusion phase encoding") == [["diffusion"], ["phase", "encoding"]]
    assert text_terms.split_words("Field Maps for BOLD") == [["field", "maps"], ["bold"]]


def test_the_longest_phrase_wins(listed) -> None:
    assert text_terms.split_words("opposite phase encoding") == [["opposite", "phase", "encoding"]]


def test_stop_words_inside_a_phrase_stay(listed) -> None:
    assert text_terms.split_words("theory of mind task") == [["theory", "of", "mind"], ["task"]]
    assert text_terms.split_words("theory of the mind") == [["theory"], ["mind"]]


def test_a_hyphenated_word_joins_but_is_never_cut(listed) -> None:
    assert text_terms.split_words("resting-state fMRI") == [["resting", "state", "fmri"]]
    assert text_terms.split_words("phase-encoding") == [["phase", "encoding"]]
    assert text_terms.split_words("pre-phase encoding") == [["pre", "phase"], ["encoding"]]


def test_unlisted_neighbours_stay_apart(listed) -> None:
    assert text_terms.split_words("encoding phase") == [["encoding"], ["phase"]]


def test_the_phrase_survives_the_placeholder_and_the_query(listed) -> None:
    macro = text_terms.format_text_match(["diffusion phase encoding", "theory of mind"])
    assert macro == "text_match('diffusion phase-encoding | theory-of-mind')"
    terms = text_terms.parse_alternatives("diffusion phase-encoding | theory-of-mind")
    assert terms == [[["diffusion"], ["phase", "encoding"]], [["theory", "of", "mind"]]]
    assert tsquery.build_filter_tsquery(terms) == "(diffusion & (phase <-> encoding)) | (theory <-> of <-> mind)"


def test_the_list_holds_only_phrases() -> None:
    phrases = phrase_terms.read()
    assert phrases and all(len(parts) > 1 for parts in phrases)
    assert ("phase", "encoding") in phrases


def test_no_phrase_ends_in_a_word_searches_drop() -> None:
    dropped = text_terms.TASK_CONTEXT_WORDS | text_terms.POPULATION_WORDS
    assert not [p for p in phrase_terms.read() if p[-1] in dropped]


def test_a_loose_term_keeps_a_phrase_whole(listed) -> None:
    terms = text_terms.parse_alternatives(text_terms.format_text_match(["opposite phase encoding sequence"])
                                          .split("'")[1])
    # No frequencies: the longest word, and a phrase is one word.
    assert tsquery.build_filter_tsquery(terms, "loose") == "(opposite <-> phase <-> encoding)"


def test_the_task_fallback_keeps_the_phrase_and_drops_task(listed) -> None:
    assert text_terms.format_task_text_match(["theory of mind task"]) == "text_match('theory-of-mind', 'short')"


def test_a_label_may_not_cut_a_closed_phrase(listed) -> None:
    assert phrase_terms.cuts_a_phrase("opposite phase encoding", "encoding")
    assert not phrase_terms.cuts_a_phrase("opposite phase encoding", "phase encoding")
    assert phrase_terms.cuts_a_phrase("diffusion phase encoding", "encoding")
    assert not phrase_terms.cuts_a_phrase("diffusion phase encoding", "phase encoding")
    assert not phrase_terms.cuts_a_phrase("diffusion phase encoding", "diffusion")
    assert not phrase_terms.cuts_a_phrase("memory encoding", "encoding")


def test_a_label_may_cut_an_open_phrase(listed) -> None:
    # "sleep eeg" is EEG; "opposite phase encoding" is phase encoding.
    assert not phrase_terms.cuts_a_phrase("sleep eeg", "eeg")
    assert not phrase_terms.reorders_a_phrase("sleep eeg", "eeg sleep")


def test_a_label_may_not_reorder_a_phrase(listed) -> None:
    assert phrase_terms.reorders_a_phrase("phase encoding", "encoding phase")
    assert phrase_terms.reorders_a_phrase("phase encoding", "the encoding phase block")
    assert not phrase_terms.reorders_a_phrase("phase encoding", "phase encoding retinotopy")
    assert not phrase_terms.reorders_a_phrase("encoding phase", "phase encoding")
