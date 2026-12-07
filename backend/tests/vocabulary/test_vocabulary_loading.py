"""Vocabulary files that cannot be read are logged and the search goes on
without them (backend/vocabulary/concepts/reference_vocabulary.py, backend/vocabulary/concepts/group_labels.py); a missing
optional file stays silent."""
from __future__ import annotations

import logging

import pytest

from vocabulary.concepts import group_labels
from vocabulary.concepts import reference_vocabulary


def test_a_broken_reference_vocabulary_is_logged_and_left_out(monkeypatch, tmp_path, caplog):
    broken = tmp_path / "reference_vocabulary.yaml"
    broken.write_text("diagnosis: [unclosed\n")
    monkeypatch.setattr(reference_vocabulary, "PATH", broken)
    reference_vocabulary._index.cache_clear()
    try:
        with caplog.at_level(logging.WARNING):
            assert reference_vocabulary.match("diagnosis", "rasmussen") == []
        assert "not read" in caplog.text
    finally:
        reference_vocabulary._index.cache_clear()


def test_a_missing_reference_vocabulary_is_silent(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(reference_vocabulary, "PATH", tmp_path / "absent.yaml")
    reference_vocabulary._index.cache_clear()
    try:
        with caplog.at_level(logging.WARNING):
            assert reference_vocabulary.match("diagnosis", "rasmussen") == []
        assert caplog.text == ""
    finally:
        reference_vocabulary._index.cache_clear()


def test_an_unreadable_cohort_vocabulary_is_logged(monkeypatch, tmp_path, caplog):
    broken = tmp_path / "value_mappings.yaml"
    broken.write_text("diagnosis: {a: [\n")
    monkeypatch.setattr(group_labels, "_VOCABULARY", broken)
    group_labels._vocabulary.cache_clear()
    try:
        with caplog.at_level(logging.WARNING):
            assert group_labels._vocabulary() == {}
        assert "only coded diagnoses" in caplog.text
        empty = tmp_path / "empty.yaml"
        empty.write_text("")
        monkeypatch.setattr(group_labels, "_VOCABULARY", empty)
        group_labels._vocabulary.cache_clear()
        assert group_labels._vocabulary() == {}  # an empty file is no error
    finally:
        group_labels._vocabulary.cache_clear()


def test_a_word_forms_list_that_is_no_mapping_is_ignored(monkeypatch, tmp_path, caplog):
    from vocabulary.text_search import stem_collisions

    odd = tmp_path / "stem_collisions.yaml"
    odd.write_text("- just\n- a list\n")
    monkeypatch.setattr(stem_collisions, "_PATH", odd)
    stem_collisions._reviewed.cache_clear()
    try:
        with caplog.at_level(logging.WARNING):
            assert stem_collisions._reviewed() == {}
        assert "not a mapping" in caplog.text
    finally:
        stem_collisions._reviewed.cache_clear()


def test_a_failed_embedding_model_is_tried_again_later(monkeypatch):
    from vocabulary.lookup import retriever
    from vocabulary.concepts.yaml_to_llamaindex import EmbeddingIndexError

    pytest.importorskip("sentence_transformers")
    calls = []

    def build(model_name, yaml_path):
        calls.append(model_name)
        raise EmbeddingIndexError("model download failed")

    monkeypatch.setattr(retriever, "build_embedding_index", build)
    monkeypatch.setattr(retriever, "_emb_indices", {})
    monkeypatch.setattr(retriever, "_emb_failed_at", {})
    assert retriever._load_embedding_tier("m") is None
    assert retriever._load_embedding_tier("m") is None  # within the wait: not tried
    assert calls == ["m"]
    monkeypatch.setattr(retriever, "_EMB_RETRY_SECONDS", 0.0)
    assert retriever._load_embedding_tier("m") is None
    assert calls == ["m", "m"]


def test_a_bug_building_the_embedding_index_is_raised(monkeypatch):
    from vocabulary.lookup import retriever

    pytest.importorskip("sentence_transformers")

    def build(model_name, yaml_path):
        raise KeyError("terms")

    monkeypatch.setattr(retriever, "build_embedding_index", build)
    monkeypatch.setattr(retriever, "_emb_indices", {})
    monkeypatch.setattr(retriever, "_emb_failed_at", {})
    with pytest.raises(KeyError):
        retriever._load_embedding_tier("m")
