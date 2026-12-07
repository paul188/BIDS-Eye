"""Embeddings of dataset texts (services/indexing/text_embeddings.py), with a
fake embedder: the tests need no model."""

from __future__ import annotations

import hashlib
import uuid
from typing import Sequence

import numpy as np
from sqlalchemy import text

from vocabulary.text_search import text_sources
from services.indexing import text_embeddings as te
from services.schema.check import MissingSchemaError
from tests.postgres import needs_postgres, rolled_back

_DIMENSIONS = 16


class _WordEmbedder:
    """A vector per text from its words, each word one fixed direction: texts
    that share words are close, texts that share none are orthogonal-ish."""
    model = "test/words"

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        rows = []
        for value in texts:
            vector = np.zeros(_DIMENSIONS, dtype=np.float32)
            for word in value.lower().split():
                vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % _DIMENSIONS] += 1
            rows.append(vector / (np.linalg.norm(vector) or 1))
        return np.array(rows)


def test_nearest_ranks_datasets_by_their_closest_text():
    a, b = uuid.uuid4(), uuid.uuid4()
    index = te.EmbeddingIndex(
        [(a, "name"), (a, "llm_profile"), (b, "name")],
        np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32))
    matches = index.nearest(np.array([0.8, 0.6]), k=5)
    # a: its title (0.8) and its profile (0.96); the profile counts.
    assert [(m.dataset_id, m.source.column) for m in matches] == [(a, "llm_profile"), (b, "name")]
    assert matches[0].score > matches[1].score
    assert matches[0].source.shown_as == "README summary"
    assert index.nearest(np.array([0.8, 0.6]), k=1)[0].dataset_id == a
    # b's only text scores 0, under min_score.
    assert index.nearest(np.array([1.0, 0.0]), min_score=0.5) == [
        te.Match(a, text_sources.source_named("name"), 1.0)]


def test_an_empty_index_finds_nothing():
    assert te.EmbeddingIndex([], np.zeros((0, 0))).nearest(np.array([1.0])) == []


def test_the_hash_names_model_and_text():
    assert te.text_sha("m", "x") == te.text_sha("m", "x")
    assert te.text_sha("m", "x") != te.text_sha("n", "x")
    assert te.text_sha("m", "x") != te.text_sha("m", "y")


_INSERT = text(
    "INSERT INTO bids_datasets (id, root_path, description, name, bids_version, dataset_type, "
    "source_type, accession_id, llm_profile) VALUES (:id, :root, '{}', :name, 'unknown', 'raw', "
    "'openneuro', :acc, :profile)")


@needs_postgres
def test_run_embeds_what_is_missing_or_changed(migrated_database: str) -> None:
    sleep, memory = uuid.uuid4(), uuid.uuid4()
    embedder = _WordEmbedder()

    async def work(conn):
        await conn.execute(_INSERT, [
            {"id": sleep, "root": "/test/ds990001", "name": "Sleep deprivation study",
             "acc": "ds990001", "profile": "Healthy adults kept awake for one night"},
            {"id": memory, "root": "/test/ds990002", "name": "Memory in older adults",
             "acc": "ds990002", "profile": None},
        ])
        accessions = ["ds990001", "ds990002"]
        first = await te.run(conn, embedder, accessions)
        again = await te.run(conn, embedder, accessions)
        await conn.execute(text("UPDATE bids_datasets SET name = 'Sleep loss study', "
                                "llm_profile = NULL WHERE id = :id"), {"id": sleep})
        changed = await te.run(conn, embedder, accessions)
        index = await te.EmbeddingIndex.load(conn, embedder.model)
        return first, again, changed, index

    first, again, changed, index = rolled_back(migrated_database, work)
    assert (first["embedded"], first["empty"]) == (3, 1)
    assert (again["embedded"], again["unchanged"]) == (0, 3)
    assert (changed["embedded"], changed["removed"], changed["unchanged"]) == (1, 1, 1)
    # Two vectors are left: both titles.
    assert len(index) == 2
    best = index.nearest(embedder.embed(["memory in older adults"])[0], k=1)[0]
    assert (best.dataset_id, best.source.column) == (memory, "name")


@needs_postgres
def test_run_needs_the_migration(migrated_database: str) -> None:
    async def work(conn):
        await conn.execute(text(f"DROP TABLE {te.TABLE}"))
        try:
            await te.run(conn, _WordEmbedder())
        except MissingSchemaError:
            return True
        return False

    assert rolled_back(migrated_database, work)
