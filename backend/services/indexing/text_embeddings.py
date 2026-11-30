"""
services/indexing/text_embeddings.py
------------------------------------
Embeddings of dataset texts, to find a dataset by meaning where it shares no
word with the question: "memory problems in old age" and a profile that says
"mild cognitive impairment".

Which texts: backend/vocabulary/text_sources.py, EMBEDDED_TEXT (the title and
the LLM's README profile). Stored in bids_text_embeddings (migration 0009),
one vector per dataset, text and model, of unit length.

    run(conn, embedder)                 embed what is missing or changed
    EmbeddingIndex.load(conn, model)    every vector of one model, in memory
    index.nearest(embedder.embed([question])[0], k=10)
                                        the closest datasets, each with the
                                        text that matched

A sketch: nothing in the search calls this yet. Whether it finds datasets the
full-text search misses, and which model to use, is for a benchmark to say
first (ingest/backfill/embed_texts.py runs and queries it by hand). The
backend image has no embedding model installed (sentence-transformers is the
backend's optional [embeddings] extra), so an embedder for production is
still open: a local model, or an embedding API.

The catalogue is small (about 1,700 datasets, two texts each), so the
vectors are compared in memory with numpy and the database needs no pgvector.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import text_sources
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY, REAL

log = logging.getLogger(__name__)

TABLE = "bids_text_embeddings"

# A small general sentence model (384 dimensions). BioLORD and SapBERT, which
# the vocabulary retriever uses, are trained on concept names, not sentences.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    """Turns texts into vectors of unit length, one row per text."""
    model: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """A local sentence-transformers model, downloaded on first use.

    Needs the backend's [embeddings] extra (pip install -e "backend[embeddings]").
    """

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = model
        self._model = SentenceTransformer(model)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(list(texts), normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class SchemaMissingError(Exception):
    """bids_text_embeddings does not exist yet: run `alembic upgrade head`."""


def text_sha(model: str, value: str) -> str:
    """What a stored vector was made from: the model and the text."""
    return hashlib.sha256(f"{model}\n{value}".encode("utf-8")).hexdigest()


# ── Filling the table ─────────────────────────────────────────────────────────

_UPSERT_SQL = text(f"""
    INSERT INTO {TABLE} (dataset_id, source, model, text_sha, vector, embedded_at)
    VALUES (:dataset_id, :source, :model, :text_sha, :vector, now())
    ON CONFLICT (dataset_id, source, model) DO UPDATE
    SET text_sha = EXCLUDED.text_sha, vector = EXCLUDED.vector, embedded_at = now()
""").bindparams(bindparam("vector", type_=ARRAY(REAL)))

_DELETE_SQL = text(f"DELETE FROM {TABLE} WHERE dataset_id = :dataset_id AND source = :source "
                   "AND model = :model")


@dataclass(frozen=True)
class _Pending:
    dataset_id: Any
    source: str
    value: str
    sha: str


async def _table_exists(conn: Any) -> bool:
    return bool((await conn.execute(text(f"SELECT to_regclass('{TABLE}') IS NOT NULL"))).scalar())


async def run(conn: Any, embedder: Embedder, accessions: Optional[Sequence[str]] = None, *,
              force: bool = False, batch_size: int = 64) -> Counter:
    """Embed the texts of EMBEDDED_TEXT whose stored vector is missing or was
    made from another text (default: every dataset). Removes the vector of a
    text that became empty. The caller commits.

    Returns counts: embedded, unchanged, removed, empty.
    """
    if not await _table_exists(conn):
        raise SchemaMissingError(f"missing table {TABLE}: run `alembic upgrade head` in backend/ first")
    sources = [source.column for source in text_sources.EMBEDDED_TEXT]
    where, params = "", {}
    if accessions:
        where, params = "WHERE accession_id = ANY(:acc)", {"acc": list(accessions)}
    rows = (await conn.execute(text(
        f"SELECT id, {', '.join(sources)} FROM bids_datasets {where} ORDER BY accession_id"),
        params)).mappings().all()
    stored = {(row.dataset_id, row.source): row.text_sha for row in (await conn.execute(
        text(f"SELECT dataset_id, source, text_sha FROM {TABLE} WHERE model = :model"),
        {"model": embedder.model})).all()}

    stats: Counter = Counter()
    pending: List[_Pending] = []
    for row in rows:
        for source in sources:
            value = (row[source] or "").strip()
            key = (row["id"], source)
            if not value:
                stats["empty"] += 1
                if key in stored:
                    await conn.execute(_DELETE_SQL, {"dataset_id": row["id"], "source": source,
                                                     "model": embedder.model})
                    stats["removed"] += 1
                continue
            sha = text_sha(embedder.model, value)
            if not force and stored.get(key) == sha:
                stats["unchanged"] += 1
                continue
            pending.append(_Pending(row["id"], source, value, sha))

    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        # The model runs outside the event loop: a batch takes a moment on a CPU.
        vectors = await asyncio.to_thread(embedder.embed, [p.value for p in chunk])
        await conn.execute(_UPSERT_SQL, [
            {"dataset_id": p.dataset_id, "source": p.source, "model": embedder.model,
             "text_sha": p.sha, "vector": [float(x) for x in vector]}
            for p, vector in zip(chunk, vectors)])
        stats["embedded"] += len(chunk)
        log.info("embedded %d of %d texts", stats["embedded"], len(pending))
    return stats


# ── Finding the closest datasets ──────────────────────────────────────────────

@dataclass(frozen=True)
class Match:
    """A dataset close to the question, and the text of it that is closest."""
    dataset_id: Any
    source: text_sources.TextSource
    score: float   # cosine similarity, -1 to 1


class EmbeddingIndex:
    """Every stored vector of one model, as one matrix."""

    def __init__(self, keys: Sequence[Tuple[Any, str]], vectors: np.ndarray) -> None:
        self._keys = list(keys)
        self._vectors = vectors

    @classmethod
    async def load(cls, conn: Any, model: str) -> "EmbeddingIndex":
        rows = (await conn.execute(text(
            f"SELECT dataset_id, source, vector FROM {TABLE} WHERE model = :model "
            "ORDER BY dataset_id, source"), {"model": model})).all()
        vectors = np.array([row.vector for row in rows], dtype=np.float32) if rows else np.zeros((0, 0))
        return cls([(row.dataset_id, row.source) for row in rows], vectors)

    def __len__(self) -> int:
        return len(self._keys)

    def nearest(self, query: np.ndarray, k: int = 10, min_score: float = -1.0) -> List[Match]:
        """The *k* datasets closest to the unit vector *query*, best first; each
        once, with the text of it that is closest."""
        if not self._keys:
            return []
        scores = self._vectors @ np.asarray(query, dtype=np.float32)
        best: dict = {}
        for (dataset_id, source), score in zip(self._keys, scores.tolist()):
            if score >= min_score and (dataset_id not in best or score > best[dataset_id][1]):
                best[dataset_id] = (source, score)
        ranked = sorted(best.items(), key=lambda item: -item[1][1])[:k]
        return [Match(dataset_id, text_sources.source_named(source), score)
                for dataset_id, (source, score) in ranked]
