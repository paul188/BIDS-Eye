"""
services/sources/papers.py
--------------------------
The papers a dataset names as its own. Their title, abstract and keywords
are stored only in the paper vectors, which hold the dataset's own text too
(services/fulltext/vectors.py).
"""

from __future__ import annotations

from typing import Optional

from services.fulltext.vectors import (EXACT_FTS_COLUMN, EXACT_PAPER_FTS_COLUMN, FTS_COLUMN,
                                       PAPER_FTS_COLUMN)
from services.sources import search_index


def only_in_papers(alias: str, query: str, forms: Optional[str] = None) -> str:
    """SQL: the tsquery *query* (with the exact word *forms*) matches a paper
    of the dataset and not the dataset's own text."""
    in_papers = search_index.matches_in_forms(alias, query, PAPER_FTS_COLUMN, forms, EXACT_PAPER_FTS_COLUMN)
    in_own_text = search_index.matches_in_forms(alias, query, FTS_COLUMN, forms, EXACT_FTS_COLUMN)
    return f"({in_papers} AND NOT {in_own_text})"
