"""
services/search/search_runner.py
--------------------------------
Runs a translated search against the catalogue, one page at a time.

The first page COUNTs the cached base SQL behind the guards of
services/query_guard.py. That validates it: a query the database rejects is
repaired once by the model (or replaced by FALLBACK_SQL), and a query that
finds fewer than MIN_RESULTS datasets is re-run without its free-text-only
conditions. The first page also asks the re-ranker once. Every page then
applies ordering and LIMIT/OFFSET (services/translate/sql_rewriter.build_page_sql) and
builds the result cards (services/results/display/: dataset_cards.py, readme_snippets.py).
Changes to the query are written back to the query cache, so later pages
reuse them.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Sequence

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from contracts.results import ChipKind, DatasetSchema
from services.results.display import chips, dataset_cards, highlights, match_reasons, readme_snippets
from services import query_guard
from services.switches import Switch
from services.stores.open_searches import OpenSearch, open_search_store
from services.results.rerank import (
    CHIP_VALUES, Context, rerank_candidates, settings as rerank_settings, should_rerank,
)
from services.translate.sql_rewriter import FALLBACK_SQL as _FALLBACK_SQL, build_count_sql, build_page_sql
from llm_client import profile_available
from services.translate.text_to_sql import _correct_sql

log = logging.getLogger(__name__)

# Capped here as well as in the cache so a page can't request an unbounded slice.
MAX_PAGE_SIZE = 100
DEFAULT_PAGE_SIZE = 20
# Below this many results a free-text-only condition is dropped (see
# count_with_base_correction) ...
MIN_RESULTS = 3
# ... and only when what is left without it still narrows the catalogue.
MAX_RELAXED_RESULTS = 300


def clamp_page(page: int, page_size: int) -> tuple[int, int]:
    page = max(1, page)
    page_size = max(1, min(page_size or DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE))
    return page, page_size


class GeneratedQueryError(Exception):
    """A generated query the guards refused or the database rejected. The
    message is the reason, as self-correction is told it; the session's
    transaction may be aborted."""


async def guarded_count(session: AsyncSession, base_sql: str, params: dict) -> int:
    """COUNT of a generated query behind the guards of services/query_guard.py:
    per-transaction limits, then the static and plan checks.

    Raises GeneratedQueryError when the query is refused or fails. A lost
    connection is not the query's fault and is raised as it is."""
    await query_guard.apply_limits(session)
    count_sql = build_count_sql(base_sql)
    try:
        if base_sql != _FALLBACK_SQL:
            await query_guard.vet(session, base_sql, count_sql, params)
        result = await session.execute(text(count_sql), params)
    except query_guard.QueryRefusedError as exc:
        raise GeneratedQueryError(str(exc)) from exc
    except DBAPIError as exc:
        if exc.connection_invalidated:
            raise
        raise GeneratedQueryError(str(exc)) from exc
    return int(result.scalar() or 0)


async def count_with_base_correction(
    session: AsyncSession, query_id: str, cached: OpenSearch, question: str
) -> int:
    """Count total matching datasets, self-correcting the cached *base* SQL once
    by the model if it raises a DB error.

    Running the COUNT validates the base SQL before any page is fetched. A fix is
    persisted back to the cache so later page turns reuse the corrected base.
    """
    try:
        total = await guarded_count(session, cached.base_sql, cached.params)
        if total < MIN_RESULTS and cached.relaxed_sql and not cached.relaxed:
            # An empty or nearly empty page is the worst answer: search once
            # more without the free-text-only conditions and say so. This is
            # the check of a free-text phrase against the datasets that match
            # the other filters: a phrase that leaves fewer than MIN_RESULTS
            # of them is not used as a filter. The text rank still puts the
            # datasets that do contain the words first.
            # In a savepoint: a refused or failing fallback must not undo the
            # count above or the transaction's limits.
            try:
                async with session.begin_nested():
                    relaxed_total = await guarded_count(session, cached.relaxed_sql, cached.params)
            except GeneratedQueryError as exc:
                log.info("Search without the free-text conditions not used: %s", exc)
                relaxed_total = 0
            # Without the phrase the search must still be a search: 990 or
            # 1,400 datasets in no useful order (0 correct answers among the
            # first 20 in every measured case) are no better than none.
            if total < relaxed_total <= MAX_RELAXED_RESULTS:
                cached.base_sql = cached.relaxed_sql
                cached.relaxed = True
                cached.filter_sql = None
                cached.explanation = ((cached.explanation or "").rstrip() +
                                      " Fewer than three datasets matched every condition, so the"
                                      " free-text conditions only order the result.").strip()
                open_search_store.update(query_id, cached)
                return relaxed_total
        return total
    except GeneratedQueryError as exc:
        log.warning("Generated SQL refused or failed, asking for a correction: %s", exc)
        # Roll back the aborted transaction before any retry — without this,
        # every subsequent execute on the same session fails with
        # InFailedSQLTransactionError.
        await session.rollback()
        if not profile_available("sql"):
            raise
        corrected = await asyncio.to_thread(_correct_sql, cached.base_sql, str(exc), question)
        if corrected == cached.base_sql:
            cached.base_sql = _FALLBACK_SQL
            cached.params = {}
            cached.self_corrected = True
            open_search_store.update(query_id, cached)
            return await guarded_count(session, _FALLBACK_SQL, {})
        cached.base_sql = corrected
        cached.self_corrected = True
        open_search_store.update(query_id, cached)
        try:
            return await guarded_count(session, cached.base_sql, cached.params)
        except GeneratedQueryError as exc:
            log.warning("Corrected SQL refused or failed too, using the fallback sample: %s", exc)
            await session.rollback()
            cached.base_sql = _FALLBACK_SQL
            cached.params = {}
            open_search_store.update(query_id, cached)
            return await guarded_count(session, _FALLBACK_SQL, {})


async def build_cards(session: AsyncSession, rows: Sequence, cached: OpenSearch) -> list[DatasetSchema]:
    """Result cards of *rows*: participants, README passage, match reasons."""
    datasets = await dataset_cards.rows_to_datasets(session, rows)
    sql = cached.explainable_sql
    await readme_snippets.attach_snippets(
        session, datasets, highlights.highlight_terms(sql),
        highlights.highlight_exact_words(sql), highlights.highlight_field_strengths(sql))
    await match_reasons.attach_match_reasons(session, datasets, sql)
    return datasets


def _rest_of(chip) -> str:
    """The values a chip's label leaves out ("+3"), which the judge would not
    see; a group named on the chip ("any diagnosis") is not listed again."""
    values, shown = chip.values or [], chip.shown or 0
    rest = values[shown:] if shown else []
    if not rest:
        return ""
    more = " …" if len(rest) > CHIP_VALUES else ""
    return f" or {', '.join(rest[:CHIP_VALUES])}{more}"


def rerank_context(rows: Sequence, cached: OpenSearch) -> Context:
    """What the re-ranker gets beyond the question: the conditions in words
    (the chips), the file settings they compare and the uncertain rows' reasons."""
    sql = cached.explainable_sql
    requirements = [
        f"{chip.field}: {'not ' if chip.negated else ''}{chip.label}{_rest_of(chip)}"
        for chip in chips.for_sql(sql) if chip.kind is not ChipKind.SORT
    ]
    unsure = {str(row["id"]): row.get("uncertain_reasons") or "part of the search"
              for row in rows if row.get("uncertain_level")}
    return Context(requirements=requirements, sidecar_keys=chips.asked_sidecar_keys(sql), unsure=unsure)


async def rerank_once(
    session: AsyncSession, query_id: str, cached: OpenSearch, question: str, total: int
) -> int:
    """Let an LLM judge the first candidates and store the new order (once per query).

    Returns the total, less the results it hid (RERANK_HIDE_UNSURE)."""
    cached.rerank_done = True
    if not question or not should_rerank(
        cached.apply_relevance, total, cached.base_sql == _FALLBACK_SQL
    ):
        open_search_store.update(query_id, cached)
        return total
    candidate_sql, params = build_page_sql(
        cached.base_sql, cached.scored_filters, True,
        rerank_settings()["candidates"], 0, rank_query=cached.rank_query,
    )
    # In a savepoint: a failed read only skips the re-ranking.
    try:
        async with session.begin_nested():
            rows = (await session.execute(text(candidate_sql), {**cached.params, **params})).mappings().all()
    except SQLAlchemyError as exc:
        log.warning("Re-ranking skipped: candidates not read (%s)", exc)
        open_search_store.update(query_id, cached)
        return total
    if not Switch.RERANK_CONFIRMED.is_on():
        # Only the uncertain tier's rows: confirmed rows are never hidden, and
        # judging them too cost five times the tokens for ~3 points of P@10
        # (gold replay, 2026-12-05).
        rows = [row for row in rows if row.get("uncertain_level")]
        if not rows:
            open_search_store.update(query_id, cached)
            return total
    candidate_ids = [row["id"] for row in rows]
    result = await rerank_candidates(session, candidate_ids, question, cached.explanation,
                                     rerank_context(rows, cached))
    if result is not None:
        cached.rerank_ordered = result.ordered_ids
        cached.rerank_demoted = result.demoted_ids
        if Switch.RERANK_HIDE_UNSURE.is_on() and result.unsure_rejected:
            hidden = set(result.unsure_rejected)
            cached.rerank_hidden = result.unsure_rejected
            cached.rerank_demoted = [cid for cid in result.demoted_ids if cid not in hidden]
            total = max(total - len(hidden), 0)
            if cached.total is not None:
                cached.total = total
    open_search_store.update(query_id, cached)
    return total


async def run_page(
    session: AsyncSession,
    query_id: str,
    cached: OpenSearch,
    question: str,
    page: int,
    page_size: int,
) -> tuple[list[DatasetSchema], int]:
    """_run_page_unguarded in one of the few slots for generated SQL.

    Raises query_guard.SearchBusyError when no slot frees up in time.
    """
    async with query_guard.slot():
        return await _run_page_unguarded(session, query_id, cached, question, page, page_size)


async def _run_page_unguarded(
    session: AsyncSession,
    query_id: str,
    cached: OpenSearch,
    question: str,
    page: int,
    page_size: int,
) -> tuple[list[DatasetSchema], int]:
    """Fetch one page for a cached query: total count + the page's datasets.

    The COUNT runs first (validating / self-correcting the base SQL); the page
    query then reuses the now-validated base, so it only applies ordering +
    LIMIT/OFFSET.
    """
    if cached.total is None:
        total = await count_with_base_correction(session, query_id, cached, question)
        cached.total = total
        open_search_store.update(query_id, cached)
    else:
        total = cached.total

    if not cached.rerank_done:
        total = await rerank_once(session, query_id, cached, question, total)

    offset = (page - 1) * page_size

    def page_query(ranked: bool) -> tuple[str, dict]:
        page_sql, extra_params = build_page_sql(
            cached.base_sql,
            cached.scored_filters,
            cached.apply_relevance and ranked,
            page_size,
            offset,
            rank_query=cached.rank_query if ranked else None,
            rerank_ordered=cached.rerank_ordered,
            rerank_demoted=cached.rerank_demoted,
            rerank_hidden=cached.rerank_hidden,
        )
        return page_sql, {**cached.params, **extra_params}

    await query_guard.apply_limits(session)
    rows = None
    if cached.apply_relevance and not cached.ranking_skipped:
        # The relevance ranking checks every matched code per dataset and took
        # 98 s for "MRI datasets" and 174 s for "resting-state datasets"
        # (2026-11-14) where the unranked page takes 4-9 s. A ranked page gets
        # a short timeout of its own; past it the user gets the unranked page.
        page_sql, params = page_query(ranked=True)
        try:
            async with session.begin_nested():
                await session.execute(text(
                    f"SET LOCAL statement_timeout = '{query_guard.ranked_page_timeout()}'"))
                rows = (await session.execute(text(page_sql), params)).mappings().all()
            await query_guard.apply_limits(session)  # the page's timeout outlives its savepoint
        except DBAPIError as exc:
            if not query_guard.is_timeout(exc):
                raise
            log.warning("Ranked page too slow; serving query %s unranked", query_id)
            cached.ranking_skipped = True
            open_search_store.update(query_id, cached)
    if rows is None:
        page_sql, params = page_query(ranked=False)
        rows = (await session.execute(text(page_sql), params)).mappings().all()
    datasets = await build_cards(session, rows, cached)
    await dataset_cards.attach_descriptions(session, datasets)
    return datasets, total
