"""What the resolve stage passes on: the codes it matched, with their scores."""

from __future__ import annotations

from pydantic import BaseModel


class ScoredFilter(BaseModel):
    """A code the question asks for and how well it matched (0..1); datasets
    that have the code rank higher (sql_rewriter._inject_relevance_cte)."""
    field: str
    code: str
    score: float
