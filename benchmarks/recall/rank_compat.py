"""The rank of a translation, from backends before and after RankQuery.

Older backends carry it as the string rank_tsquery ("stemmed#exact"), newer
ones as rank_query, a RankQuery (contracts/rank_query.py). These helpers read
and pass on whichever the backend on sys.path has, and write either to JSON.
They also find build_page_sql and pass it the re-ranked order, wherever the
backend keeps them.
"""
from __future__ import annotations

import dataclasses
import inspect
from typing import Any, Callable, Dict


def rank_of(result: Any) -> Any:
    """The rank of a translation, rewrite result or OpenSearch; None without one."""
    if hasattr(result, "rank_query"):
        return result.rank_query
    return getattr(result, "rank_tsquery", None)


def rank_kwargs(target: Callable[..., Any], rank: Any) -> Dict[str, Any]:
    """The keyword argument that passes *rank* to build_page_sql or OpenSearch."""
    name = "rank_query" if "rank_query" in inspect.signature(target).parameters else "rank_tsquery"
    return {name: rank}


def rank_json(rank: Any) -> Any:
    """*rank* as JSON: a RankQuery as a dict, the old string as it is."""
    return dataclasses.asdict(rank) if dataclasses.is_dataclass(rank) else rank


def page_sql_builder() -> Callable[..., Any]:
    """build_page_sql of the backend on sys.path: search_pipeline/rank/page_sql.py,
    before that services/results/page_sql.py, before that the SQL rewriter."""
    try:
        from search_pipeline.rank.page_sql import build_page_sql
    except ImportError:
        try:
            from services.results.page_sql import build_page_sql  # type: ignore[no-redef]
        except ImportError:
            from services.translate.sql_rewriter import build_page_sql  # type: ignore[no-redef]
    return build_page_sql


def rerank_kwargs(build_page_sql: Callable[..., Any], cached: Any) -> Dict[str, Any]:
    """The keyword arguments that pass an OpenSearch's re-ranked order to build_page_sql:
    one RerankOrder (rerank), or before it its three lists."""
    params = inspect.signature(build_page_sql).parameters
    if "rerank" in params:
        return {"rerank": getattr(cached, "rerank", None)}
    kwargs = {}
    if "rerank_ordered" in params:
        kwargs.update(rerank_ordered=cached.rerank_ordered, rerank_demoted=cached.rerank_demoted)
    if "rerank_hidden" in params:
        kwargs["rerank_hidden"] = cached.rerank_hidden
    return kwargs


def reranked(cached: Any) -> int:
    """How many candidates the re-ranker moved; 0 without re-ranking."""
    order = getattr(cached, "rerank", None)
    if order is not None:
        return order.judged
    return len(getattr(cached, "rerank_ordered", None) or []) + len(getattr(cached, "rerank_demoted", None) or [])
