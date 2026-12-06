"""
page_sql.py
-----------
The SQL of one result page: the cached base query of a search, ranked
(services/results/rankers.py), re-ranked (rerank.py) and cut to a page.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

try:  # pragma: no cover - exercised in environments that have sqlglot installed
    from sqlglot import exp, parse_one
    from sqlglot.errors import SqlglotError
except ImportError:  # pragma: no cover - keep the page usable when the dep is absent locally
    exp = None  # type: ignore[assignment]
    parse_one = None  # type: ignore[assignment]
    SqlglotError = ()  # type: ignore[assignment,misc]  # nothing is parsed, so nothing to catch

from sql_text import sql_string
from services.fulltext import ranking
from services.fulltext.ranking import other_words_only_expression as _other_words_only
from services.results.rankers import DEFAULT_RANKER, Ranker, ResultColumns, order_by
from services.schema.fields import CONCEPT_FIELDS, CatalogueField
from services.schema.tables import datasets as _datasets
from services.sources import query as source_query
from services.sources import rows as dataset_rows
from services.translate import sql_rewriter as _sql_rewriter
from services.uncertain import tier as _uncertain_tier

_CODE_RE = re.compile(r"^[A-Za-z0-9_]+$")


def build_page_sql(
    base_sql: str,
    scored_filters: list,
    apply_relevance: bool,
    limit: int,
    offset: int,
    rank_query: Optional[ranking.RankQuery] = None,
    rerank_ordered: Optional[Sequence[str]] = None,
    rerank_demoted: Optional[Sequence[str]] = None,
    ranker: Ranker = DEFAULT_RANKER,
    rerank_hidden: Optional[Sequence[str]] = None,
) -> tuple[str, dict[str, Any]]:
    """Wrap a cached base query for one page of results.

    The order of the page is *ranker*'s (services/results/rankers.py);
    this function only tells it what the rows carry.

    Relevance ordering is layered on only when requested so the cached base
    query can be reused across pages without rebaking the sort order.

    *rerank_ordered* / *rerank_demoted* are dataset ids from the LLM
    re-ranker (services/results/rerank.py): the first come first in that order,
    the second last, everything else keeps the relevance order between.
    *rerank_hidden* are left out (rerank.py, RERANK_HIDE_UNSURE).
    Their parameters are added after the last sqlglot pass, which would
    otherwise re-render them.
    """
    ordered = (
        _inject_relevance_cte(base_sql, scored_filters, rank_query, ranker)
        if apply_relevance else base_sql
    )
    ranked = ordered != base_sql
    ordered = _sql_rewriter.executed_sql(ordered)
    params: dict[str, Any] = {"_limit": limit, "_offset": offset}
    judged = bool(rerank_ordered or rerank_demoted)
    if judged:
        params["_rr_top"] = [str(i) for i in (rerank_ordered or [])]
        params["_rr_low"] = [str(i) for i in (rerank_demoted or [])]
    hide = ""
    if rerank_hidden:
        params["_rr_hide"] = [str(i) for i in rerank_hidden]
        hide = "WHERE NOT page_result.id = ANY(CAST(:_rr_hide AS uuid[]))\n"
    # Confirmed results first, then the uncertain tier (services/uncertain/tier.py).
    tiered = _uncertain_tier.LEVEL_COLUMN in base_sql
    if not (tiered or judged or ranked) and _has_top_level_order(base_sql):
        # An order the user asked for ("the largest first") is kept:
        # sorting the page again would undo the request. Rows that tie in
        # it are told apart by id, so pages cannot repeat or skip one.
        ordered = _order_ties_by_id(ordered)
        order_clause = ""
    else:
        # Postgres does not promise to keep a subquery's order, and
        # LIMIT/OFFSET over an unordered or tied result can repeat or skip
        # rows between pages. So the page orders itself.
        order_clause = order_by(ranker, ResultColumns(
            row="page_result",
            has_evidence=tiered,
            evidence_columns=tuple(_uncertain_tier.kind_level_columns(base_sql).items()),
            has_corroboration=f" AS {_uncertain_tier.CORROBORATION_COLUMN}" in base_sql,
            has_judgment=judged,
            has_other_words=ranked and _other_words_only("ft", rank_query) is not None,
            has_scores=ranked,
            has_subjects=tiered or judged or ranked or "subject_count" in base_sql,
        )) + "\n"
    sql = (
        f"SELECT * FROM (\n{ordered}\n) AS page_result\n"
        f"{hide}{order_clause}"
        "LIMIT :_limit OFFSET :_offset"
    )
    return sql, params


def _inject_relevance_cte(
    sql: str, scored_filters: list, rank_query: Optional[ranking.RankQuery] = None,
    ranker: Ranker = DEFAULT_RANKER,
) -> str:
    """Wrap the base SQL so each row gets its scores, ordered as *ranker* says.

    relevance_score  sum of the RAG scores of the canonical codes the
                     dataset really has (structured match)
    text_rank        0..1 full-text rank of the dataset text against the
                     question's free-text terms (services/fulltext/ranking.py)
    other_words_only only for a search widened with other words: true
                     for a dataset that matches those and not the
                     user's own

    The default ranker orders by the sum of the two scores, so a dataset
    with a diagnosis row and the term in its title beats one with only
    either, and a dataset that merely mentions the term in its README
    comes last.
    """
    rows: list[str] = []
    field_cols: dict[str, tuple[str, str]] = {}
    for scored_filter in scored_filters or []:
        if isinstance(scored_filter, dict):
            field = scored_filter.get("field")
            code = scored_filter.get("code")
            score = scored_filter.get("score")
        else:
            field = getattr(scored_filter, "field", None)
            code = getattr(scored_filter, "code", None)
            score = getattr(scored_filter, "score", None)

        if field not in CONCEPT_FIELDS or not code or score is None:
            continue
        if not _CODE_RE.match(str(code)):
            continue

        stored = CatalogueField(field).stored
        field_cols[field] = (stored.table, stored.column)
        rows.append(f"({sql_string(field)}, {sql_string(str(code))}, {float(score):.4f})")

    text_rank = ranking.rank_expression("ft", rank_query)
    use_text_rank = text_rank is not None
    if not rows and not use_text_rank:
        return sql

    base_sql = _sql_rewriter.normalize_sql(sql)
    with_clause = ""
    relevance_expr = "0"
    if rows:
        values_block = ",\n    ".join(rows)
        exists_clauses = [
            f"(mc.field = {sql_string(field)} AND {_matched_code_row(table, col)})"
            for field, (table, col) in field_cols.items()
        ]
        where_expr = "\n           OR ".join(exists_clauses)
        with_clause = (
            "WITH matched_codes (field, code, score) AS (\n"
            f"  VALUES\n    {values_block}\n"
            ")\n"
        )
        relevance_expr = (
            "COALESCE((\n"
            "    SELECT SUM(mc.score) FROM matched_codes mc\n"
            f"    WHERE {where_expr}\n"
            "  ), 0)"
        )

    text_rank_expr = "0"
    text_join = ""
    other_words_column = ""
    if use_text_rank:
        text_rank_expr = text_rank  # type: ignore[assignment]
        text_join = f"\n  LEFT JOIN {_datasets.name} ft ON ft.id = base.id"
        other_words = _other_words_only("ft", rank_query)
        if other_words is not None:
            other_words_column = f",\n  {other_words} AS {ranking.OTHER_WORDS_COLUMN}"
    order = order_by(ranker, ResultColumns(
        row="ranked", has_other_words=bool(other_words_column), has_scores=True,
        has_subjects=True))

    # ORDER BY cannot add two output aliases in the same SELECT, hence the
    # extra level.
    return (
        f"{with_clause}"
        "SELECT * FROM (\n"
        "  SELECT base.*,\n"
        f"  {relevance_expr} AS relevance_score,\n"
        f"  {text_rank_expr} AS text_rank{other_words_column}\n"
        f"  FROM (\n{base_sql}\n) AS base{text_join}\n"
        ") AS ranked\n"
        f"{order}"
    )


def _order_ties_by_id(sql: str) -> str:
    """*sql* with its result column ``id`` as the last ORDER BY term; unchanged
    when it cannot be parsed or has no such column."""
    if parse_one is None:
        return sql
    try:
        tree = parse_one(sql, read="postgres")
    except SqlglotError:
        return sql
    if not isinstance(tree, exp.Select) or "id" not in tree.named_selects:
        return sql
    return tree.order_by("id", dialect="postgres").sql(dialect="postgres")


def _has_top_level_order(sql: str) -> bool:
    """True when the outermost SELECT has its own ORDER BY."""
    if parse_one is not None:
        try:
            return parse_one(sql, read="postgres").args.get("order") is not None
        except SqlglotError:
            pass
    # Without a parse: an ORDER BY after the last closing parenthesis.
    return re.search(r"\bORDER\s+BY\b", sql[sql.rfind(")") + 1:], re.IGNORECASE) is not None


def _matched_code_row(table: str, column: str) -> str:
    """SQL: the result row's dataset has a row in *table* whose *column* is the matched code."""
    code = exp.column(column, table="mt").eq(exp.column("code", table="mc"))
    return source_query.sql(dataset_rows.has_row(table, code, row="mt", alias="base"))
