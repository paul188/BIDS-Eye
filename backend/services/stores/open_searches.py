"""
services/stores/open_searches.py
--------------------------------
Searches being paged through, in memory, keyed by an opaque ``query_id``.

The Text-To-SQL pipeline (LLM intent + RAG + SQL generation) is expensive and
non-deterministic, so we run it once per question and cache the resulting base
SELECT plus its ranking inputs. Pagination then reuses the cached SQL — only the
relevance ordering + LIMIT/OFFSET are re-applied per page (see
``services.results.page_sql.build_page_sql``). The client never sends SQL back; it
sends a ``query_id``, so the only SQL ever executed is server-generated.

This is a process-local dict with TTL + LRU eviction. It is correct because the
backend runs a *single* uvicorn worker (see backend/Dockerfile — the CMD has no
``--workers``; dev uses ``--reload``; tests/test_single_process.py checks the
Dockerfile and the Compose files for this). If the backend is ever scaled to multiple
workers/replicas, a query_id created on one worker won't resolve on another —
replace this with a shared store (Redis, already used by DaRe, or the DB).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, field_validator

from contracts.resolve import ScoredFilter
from services.fulltext.ranking import RankQuery, rank_from_json

# Tunables
_TTL_SECONDS = 30 * 60  # query_ids expire 30 min after creation
_MAX_ENTRIES = 500      # hard cap; oldest entries evicted first (LRU-ish)
# Below this many results a free-text-only condition is dropped (relaxed_sql,
# services/search/search_runner.count_with_base_correction) ...
MIN_RESULTS = 3
# ... and only when what is left without it still narrows the catalogue.
MAX_RELAXED_RESULTS = 300


@dataclass
class OpenSearch:
    """Everything needed to re-run any page of a translated query."""
    base_sql: str
    params: Dict[str, Any]
    scored_filters: List[ScoredFilter]
    apply_relevance: bool
    rank_query: Optional[RankQuery] = None
    explanation: Optional[str] = None
    # LLM re-ranking (services/results/rerank.py), done once on the first page.
    rerank_done: bool = False
    rerank_ordered: List[str] = field(default_factory=list)
    rerank_demoted: List[str] = field(default_factory=list)
    # Uncertain-tier rows judged 0, left out of every page (RERANK_HIDE_UNSURE).
    rerank_hidden: List[str] = field(default_factory=list)
    self_corrected: bool = False
    total: Optional[int] = None
    # The query before the uncertain tier (services/results/display/chips.py reads its
    # conditions as chips); None when chips cannot be offered.
    filter_sql: Optional[str] = None
    # The query without its free-text-only conditions; used once when the full
    # query finds nothing. *relaxed* says that it replaced base_sql.
    relaxed_sql: Optional[str] = None
    relaxed: bool = False
    # True once the relevance-ranked page was too slow (services/search/search_runner.py):
    # every page of this query is then served unranked, in one stable order.
    ranking_skipped: bool = False
    created_at: float = field(default_factory=time.monotonic)

    @property
    def explainable_sql(self) -> Optional[str]:
        """The SQL that chips, highlights and match reasons are read from;
        None once the query that runs no longer matches it."""
        return None if self.self_corrected else self.filter_sql


class SavedQuery(BaseModel):
    """An OpenSearch after its first page, as a saved search keeps it
    (services/stores/search_history.py), so that its later pages can be served
    again in the same order without a language-model call.

    *pipeline_version* is the translating code's version it was written by
    (services/stores/saved_sql.py pipeline_version)."""
    pipeline_version: str
    base_sql: str
    params: Dict[str, Any] = {}
    scored_filters: List[ScoredFilter] = []
    apply_relevance: bool = False
    rank_query: Optional[RankQuery] = None
    explanation: Optional[str] = None
    self_corrected: bool = False
    total: int
    filter_sql: Optional[str] = None
    relaxed: bool = False
    rerank_ordered: List[str] = []
    rerank_demoted: List[str] = []
    rerank_hidden: List[str] = []
    ranking_skipped: bool = False

    @field_validator("rank_query", mode="before")
    @classmethod
    def _safe_rank_query(cls, value: Any) -> Optional[RankQuery]:
        # Stored JSON goes back into SQL: unsafe parts are dropped, not refused.
        return value if isinstance(value, RankQuery) else rank_from_json(value)

    @classmethod
    def of(cls, cached: OpenSearch, pipeline_version: str) -> Optional[SavedQuery]:
        """*cached* as saved; None before its first page has run."""
        if cached.total is None or not cached.rerank_done:
            return None
        return cls(
            pipeline_version=pipeline_version, base_sql=cached.base_sql, params=cached.params,
            scored_filters=cached.scored_filters, apply_relevance=cached.apply_relevance,
            rank_query=cached.rank_query, explanation=cached.explanation,
            self_corrected=cached.self_corrected, total=cached.total,
            filter_sql=cached.filter_sql, relaxed=cached.relaxed,
            rerank_ordered=cached.rerank_ordered, rerank_demoted=cached.rerank_demoted,
            rerank_hidden=cached.rerank_hidden, ranking_skipped=cached.ranking_skipped,
        )

    def to_cached(self) -> OpenSearch:
        """A query for the cache that serves the pages as they were then: counted,
        re-ranked and, if it was, relaxed already."""
        return OpenSearch(
            base_sql=self.base_sql, params=self.params, scored_filters=self.scored_filters,
            apply_relevance=self.apply_relevance, rank_query=self.rank_query,
            explanation=self.explanation, rerank_done=True,
            rerank_ordered=self.rerank_ordered, rerank_demoted=self.rerank_demoted,
            rerank_hidden=self.rerank_hidden, self_corrected=self.self_corrected, total=self.total,
            filter_sql=self.filter_sql, relaxed=self.relaxed,
            ranking_skipped=self.ranking_skipped,
        )


class _OpenSearchStore:
    def __init__(self, ttl: float = _TTL_SECONDS, max_entries: int = _MAX_ENTRIES):
        self._ttl = ttl
        self._max = max_entries
        self._store: "Dict[str, OpenSearch]" = {}
        self._lock = threading.Lock()

    def _expired(self, entry: OpenSearch, now: float) -> bool:
        return (now - entry.created_at) > self._ttl

    def _evict(self, now: float) -> None:
        # Drop expired entries first, then trim to the size cap (oldest first).
        for key in [k for k, v in self._store.items() if self._expired(v, now)]:
            self._store.pop(key, None)
        if len(self._store) > self._max:
            for key in sorted(self._store, key=lambda k: self._store[k].created_at)[
                : len(self._store) - self._max
            ]:
                self._store.pop(key, None)

    def put(self, entry: OpenSearch) -> str:
        query_id = uuid4().hex
        with self._lock:
            self._store[query_id] = entry
            self._evict(time.monotonic())
        return query_id

    def get(self, query_id: str) -> Optional[OpenSearch]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(query_id)
            if entry is None:
                return None
            if self._expired(entry, now):
                self._store.pop(query_id, None)
                return None
            return entry

    def update(self, query_id: str, entry: OpenSearch) -> None:
        """Persist an in-place change (e.g. a self-corrected base SQL)."""
        with self._lock:
            if query_id in self._store:
                self._store[query_id] = entry


# Module-level singleton used by the query router.
open_search_store = _OpenSearchStore()
