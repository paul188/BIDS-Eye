"""
services/stores/saved_sql.py
----------------------------
Durable record of how each question was translated into SQL.

Why: the translation is made by language models and is not repeatable. The
same question gave different SQL, and different results, for 19 of 69 requests
in two runs of the same code (benchmarks/demand, 2026-11-15); one request went
from 255 results to none. A stored translation is reused for the same question,
so a user sees the same answer every time, and the rows can be checked later,
offline, against the database (review_* columns).

What is stored is the SQL, not the result: it is run again on every request, so
new datasets show up. A translation is stored only when it ran as written and
found a real result (worth_storing): an empty, relaxed or
repaired search must not become permanent. A row belongs to one version of the
translating code (pipeline_version, a hash of its source files), so a deploy
that changes the pipeline starts with a fresh cache and keeps the old rows for
comparison.

Off unless SAVED_SQL=true. The benchmark runner never reads it: it
calls text_to_sql() directly, and only the router looks here.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ValidationError, field_validator
from sqlalchemy import select, update, func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import settings_obj
from contracts.resolve import ScoredFilter
from contracts.rank_query import RankQuery, rank_from_json
from services.stores.open_searches import MIN_RESULTS, OpenSearch
from services.switches import Switch
from search_pipeline.compile.sql_rewriter import FALLBACK_SQL

log = logging.getLogger(__name__)

_BACKEND = Path(__file__).resolve().parents[2]
# Every code and vocabulary file of these folders decides what a question is
# translated into, so all of them count, new ones included (a hand-kept list
# missed the compiler, criteria.py, cohort_count.py, senses.yaml and
# stem_collisions.yaml). Not recursive: __pycache__ stays out.
_FIELDS = _BACKEND / "services" / "uncertain" / "fields"
_VERSION_DIRS = (_BACKEND / "llm", _BACKEND / "llm" / "preprocess", _BACKEND / "llm" / "preprocess" / "understand",
                 _BACKEND / "llm" / "preprocess" / "resolve", _BACKEND / "llm" / "preprocess" / "resolve" / "fields",
                 _BACKEND / "llm" / "llm_providers",
                 _BACKEND / "services" / "sources",
                 _FIELDS, _FIELDS / "age", _FIELDS / "scanner", _FIELDS / "sex",
                 _BACKEND / "vocabulary", _BACKEND / "vocabulary" / "lists",
                 *(_BACKEND / "vocabulary" / g for g in ("concepts", "conditions", "lookup", "text_search", "words")))
_VERSION_SUFFIXES = (".py", ".yaml", ".yml", ".json")
# The backend modules the translation imports (text_to_sql.py and everything
# it reaches; test_saved_sql.py checks this list against the
# imports), and the few-shot examples. database/tables/, routers/schemas.py and contracts/ (but rank_query.py) are left out:
# they define the shape of rows and responses, not the translation; so is
# exceptions/domain.py (query_guard's SearchBusyError), which only sets HTTP answers.
_VERSION_FILES = (
    _BACKEND / "services" / "database_stats" / "database_stats.py",
    _BACKEND / "services" / "schema" / "check.py",
    _BACKEND / "services" / "schema" / "precomputed.py",
    _BACKEND / "services" / "schema" / "fields.py",
    _BACKEND / "services" / "schema" / "tables.py",
    _BACKEND / "search_pipeline" / "compile" / "concept_keys.py",
    _BACKEND / "search_pipeline" / "compile" / "optional_columns.py",
    _BACKEND / "search_pipeline" / "compile" / "prompt" / "example_families.py",
    _BACKEND / "search_pipeline" / "compile" / "prompt" / "examples.py",
    _BACKEND / "search_pipeline" / "compile" / "prompt" / "few_shot_examples.json",
    _BACKEND / "search_pipeline" / "compile" / "prompt" / "instructions.py",
    _BACKEND / "search_pipeline" / "compile" / "prompt" / "schema_ddl.py",
    _BACKEND / "search_pipeline" / "compile" / "participant_query_compiler.py",
    _BACKEND / "services" / "query_guard.py",
    _BACKEND / "search_pipeline" / "compile" / "sql_rewriter.py",
    _BACKEND / "services" / "fulltext" / "text_search.py",
    _BACKEND / "services" / "fulltext" / "tsquery.py",
    _BACKEND / "services" / "fulltext" / "ranking.py",
    # Which tsqueries are safe to inline (is_safe_tsquery).
    _BACKEND / "contracts" / "rank_query.py",
    _BACKEND / "services" / "fulltext" / "vectors.py",
    _BACKEND / "services" / "fulltext" / "word_frequencies.py",
    _BACKEND / "search_pipeline" / "rank" / "rankers.py",
    _BACKEND / "search_pipeline" / "compile" / "text_to_sql.py",
    _BACKEND / "search_pipeline" / "compile" / "value_check.py",
    _BACKEND / "search_pipeline" / "compile" / "filter_refs.py",
    _BACKEND / "services" / "sql_tree.py",
    _BACKEND / "services" / "asked.py",
    _BACKEND / "services" / "schema" / "value_types.py",
    # Which sidecar keys compile, and the planner prompt's list of them.
    _BACKEND / "services" / "schema" / "sidecar_fields.py",
    _BACKEND / "services" / "switches.py",
    _BACKEND / "services" / "uncertain" / "tier.py",
    _BACKEND / "services" / "uncertain" / "classify.py",
    _BACKEND / "services" / "uncertain" / "conditions.py",
    _BACKEND / "services" / "evidence" / "__init__.py",
    _BACKEND / "services" / "evidence" / "base.py",
    _BACKEND / "services" / "evidence" / "branches.py",
    _BACKEND / "services" / "evidence" / "confirmed.py",
    _BACKEND / "services" / "evidence" / "contradicted.py",
    _BACKEND / "services" / "evidence" / "possible.py",
    _BACKEND / "services" / "evidence" / "probable.py",
    _BACKEND / "services" / "uncertain" / "text.py",
    _BACKEND / "services" / "fulltext" / "word_form_counts.py",
    _BACKEND / "database" / "worker.py",
    _BACKEND / "config" / "settings.py",
)
_VERSION_SWITCHES = (Switch.UNCERTAIN_TIER, Switch.UNCERTAIN_POSSIBLE, Switch.TEXT_SEARCH_PAPERS,
                     Switch.TEXT_SEARCH_EXACT, Switch.SQL_EXAMPLES, Switch.FILTER_REFS)
_VERSION_SETTINGS = ("UNCERTAIN_MAX_UNSURE",)
_version: Optional[str] = None


def version_paths() -> list:
    """The files pipeline_version() reads, in a fixed order."""
    import llm_client
    # Models, seed and fallback order: the LLM config in use (LLM_CONFIG_PATH or the default).
    paths = list(_VERSION_FILES) + [llm_client.config_path()]
    for directory in _VERSION_DIRS:
        if directory.is_dir():
            paths.extend(sorted(p for p in directory.iterdir()
                                if p.is_file() and p.suffix in _VERSION_SUFFIXES))
    return paths


def enabled() -> bool:
    return Switch.SAVED_SQL.is_on()


def pipeline_version() -> str:
    """Hash of the translating code and vocabulary, plus the settings that change its output."""
    global _version
    if _version is None:
        digest = hashlib.sha256()
        for path in version_paths():
            # The name too: a renamed or added file is a different pipeline.
            digest.update(f"{path.parent.name}/{path.name}\0".encode())
            try:
                digest.update(path.read_bytes())
            except OSError:
                digest.update(b"missing")
        for switch in _VERSION_SWITCHES:
            digest.update(f"{switch}={switch.is_on()};".encode())
        for name in _VERSION_SETTINGS:
            digest.update(f"{name}={getattr(settings_obj, name)};".encode())
        _version = digest.hexdigest()[:16]
    return _version


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                        "\u2013": "-", "\u2014": "-"})


def normalize(question: str) -> str:
    """The text two questions must share to count as the same question.

    Case, spacing, the kind of quote marks and dashes, invisible characters
    (zero-width spaces, soft hyphens, as pasted from PDFs) and punctuation at
    the end are ignored. Every word and number stays: "with" and "without",
    "at least 40" and "at most 40" must never share a key. Two questions that
    share a key get the same stored translation for good, so this is an
    equality of text, not of meaning: no stopwords, stems or synonyms.

    Also the key under which identical running searches are merged
    (search_pipeline/retrieve/search.py ask). A change here needs no new pipeline_version: a
    stored row is the translation of its normalised text, whatever form the
    question came in.
    """
    text = unicodedata.normalize("NFKC", question or "").translate(_QUOTES)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf").casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip(".?! ").strip()


def _key(question: str) -> str:
    return hashlib.sha256(f"{pipeline_version()}\n{normalize(question)}".encode()).hexdigest()


class SavedSql(BaseModel):
    """A translation as the payload column holds it (CachedTranslation,
    QueryLog). The field names are the JSON keys of the rows already
    written, so a rename here needs the old name kept as an alias."""
    sql: str
    params: Dict[str, Any] = {}
    scored_filters: List[ScoredFilter] = []
    apply_relevance: bool = False
    rank_query: Optional[RankQuery] = None
    explanation: Optional[str] = None
    filter_sql: Optional[str] = None
    relaxed_sql: Optional[str] = None
    relaxed: bool = False
    # Who wrote the SQL (schemas.TextToSQLResult.sql_path).
    sql_path: Optional[str] = None

    @field_validator("rank_query", mode="before")
    @classmethod
    def _safe_rank_query(cls, value: Any) -> Optional[RankQuery]:
        # Stored JSON goes back into SQL: unsafe parts are dropped, not refused.
        return value if isinstance(value, RankQuery) else rank_from_json(value)

    def to_json(self) -> str:
        """The text of the payload column. TypeError for a value json cannot encode."""
        return json.dumps(self.model_dump(), ensure_ascii=False)


async def get(session: AsyncSession, question: str) -> Optional[SavedSql]:
    """The stored translation of *question* for the running code version, or None.

    A database error reading it gives None (the question is translated anew);
    one counting the hit only costs the count: the translation is still
    returned, since translating anew is what the store exists to avoid."""
    if not enabled():
        return None
    from database.tables.translation_cache import CachedTranslation, CachedTranslationVerdict
    try:
        row = (await session.execute(
            select(CachedTranslation).where(CachedTranslation.key == _key(question))
        )).scalar_one_or_none()
    except SQLAlchemyError:
        log.warning("saved SQL: lookup failed", exc_info=True)
        await session.rollback()
        return None
    if row is None or row.review_verdict == CachedTranslationVerdict.WRONG:
        return None
    key = row.key
    try:
        payload = SavedSql.model_validate_json(row.payload)
    except ValidationError as exc:  # written by put(), so never expected
        log.error("saved SQL: stored payload of %s is not a translation: %s", key, exc)
        return None
    try:
        await session.execute(
            update(CachedTranslation).where(CachedTranslation.key == key)
            .values(hits=CachedTranslation.hits + 1, last_used_at=func.now())
        )
        await session.commit()
    except SQLAlchemyError:
        log.warning("saved SQL: hit of %s not counted", key, exc_info=True)
        await session.rollback()
    return payload


def worth_storing(cached: OpenSearch, total: int) -> bool:
    """Whether a new translation becomes the stored answer to its question.

    Only one that ran as written and found a real result. The stored SQL is
    reused for good, so these get a fresh attempt next time instead:
    - an emergency fallback or a model-repaired SQL (self_corrected);
    - a relaxed re-run: it depends on how many datasets matched that day, and
      stored it would never again try the full conditions;
    - fewer than MIN_RESULTS results, the case the relaxed re-run is for.
    """
    return (total >= MIN_RESULTS
            and cached.base_sql != FALLBACK_SQL
            and not cached.self_corrected
            and not cached.relaxed)


async def put(session: AsyncSession, question: str, payload: SavedSql,
              cached: OpenSearch, total: int) -> None:
    """Store a translation that is worth storing (worth_storing).

    The first translation of a question stays: when two workers store the
    same question at once, the second insert does nothing (ON CONFLICT), where
    it used to fail on the primary key and log a traceback. A database error
    is logged and the search answers anyway; anything else is a bug and is
    raised.
    """
    if not enabled() or not worth_storing(cached, total):
        return
    from sqlalchemy.dialects.postgresql import insert

    from database.tables.translation_cache import CachedTranslation
    statement = insert(CachedTranslation).values(
        key=_key(question), pipeline_version=pipeline_version(), question=question,
        question_normalized=normalize(question),
        payload=payload.to_json(), total_at_creation=total,
    ).on_conflict_do_nothing(index_elements=[CachedTranslation.key])
    try:
        await session.execute(statement)
        await session.commit()
    except SQLAlchemyError:
        log.warning("saved SQL: store failed", exc_info=True)
        await session.rollback()
