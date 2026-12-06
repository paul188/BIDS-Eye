"""What the resolve stage passes on: the codes it matched, with their scores."""

from __future__ import annotations

from pydantic import BaseModel


class ScoredFilter(BaseModel):
    """A code the question asks for and how well it matched (0..1), made by
    preprocess/resolve/rag.py; datasets that have the code rank higher (page_sql._inject_relevance_cte)."""
    field: str   # a CatalogueField value
    code: str
    score: float
