"""
services/translate/result.py
----------------------------
What the translation of a question returns (services/translate/text_to_sql.py).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from services.fulltext.ranking import RankQuery


class ScoredFilter(BaseModel):
    """A code the question asks for and how well it matched (0..1); datasets
    that have the code rank higher (sql_rewriter._inject_relevance_cte)."""
    field: str
    code: str
    score: float


class TextToSQLResult(BaseModel):
    """Output contract for the Text-To-SQL translation layer."""
    sql: str
    params: Dict[str, Any] = {}
    explanation: Optional[str] = None
    self_corrected: bool = False
    # Ranking inputs, applied in postprocessing (not baked into `sql`) so the
    # base SELECT can be cached and reused across pages.
    scored_filters: List[ScoredFilter] = []
    apply_relevance: bool = False
    # Full-text queries that rank the result (services/fulltext/ranking.py); None
    # when the question has no text terms.
    rank_query: Optional[RankQuery] = None
    # Number of first candidates an LLM judged and reordered; None = not re-ranked.
    reranked: Optional[int] = None
    # The query before the uncertain tier wraps it, read for the filter chips
    # (services/results/display/chips.py). Server-side only.
    filter_sql: Optional[str] = Field(default=None, exclude=True)
    # The query without its free-text-only conditions (empty-result fallback).
    relaxed_sql: Optional[str] = Field(default=None, exclude=True)
    # datatype / suffix / task values no dataset has, corrected or dropped
    # before the query ran (services/translate/value_check.py).
    value_fixes: List[str] = []
    # Who wrote the SQL: "compiled", "model: <why the compiler declined>" or
    # "keyword". For query_log only; holds no words of the question.
    sql_path: Optional[str] = Field(default=None, exclude=True)
