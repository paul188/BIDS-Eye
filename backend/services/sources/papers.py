"""
services/sources/papers.py
--------------------------
The papers a dataset names (bids_dataset_papers links it to bids_papers;
role 'primary': its own paper). Their title, abstract and keywords are
searched in the paper vectors, which hold the dataset's own text too
(services/fulltext/vectors.py). bids_datasets.paper_relation holds whether
a checked paper reports the dataset (services/indexing/dataset_description.py).
"""

from __future__ import annotations

from typing import Optional

from services.fulltext.vectors import (EXACT_FTS_COLUMN, EXACT_PAPER_FTS_COLUMN, FTS_COLUMN,
                                       PAPER_FTS_COLUMN)
from services.schema.tables import dataset_papers, datasets, papers
from services.sources import rows, search_index

_PRIMARY = "dp.role = 'primary'"


def only_in_papers(alias: str, query: str, forms: Optional[str] = None) -> str:
    """SQL: the tsquery *query* (with the exact word *forms*) matches a paper
    of the dataset and not the dataset's own text."""
    in_papers = search_index.matches_in_forms(alias, query, PAPER_FTS_COLUMN, forms, EXACT_PAPER_FTS_COLUMN)
    in_own_text = search_index.matches_in_forms(alias, query, FTS_COLUMN, forms, EXACT_FTS_COLUMN)
    return f"({in_papers} AND NOT {in_own_text})"


def has_primary_paper(alias: str) -> str:
    """SQL: the dataset names a paper as its own."""
    return rows.exists(dataset_papers.name, "dp", alias, _PRIMARY)


def primary_papers(alias: str, what: str, where: Optional[str] = None) -> str:
    """SQL: SELECT *what* over the dataset's own papers (the link as dp, the
    paper as p), for which *where* holds."""
    condition = f" AND {where}" if where else ""
    return (f"SELECT {what} FROM {dataset_papers.name} dp JOIN {papers.name} p ON p.id = dp.paper_id "
            f"WHERE dp.dataset_id = {alias}.id AND {_PRIMARY}{condition}")


def relation(alias: str, key: str) -> str:
    """SQL: one key of the dataset's checked paper relation, as text
    ('paper_key', 'relation', 'shown')."""
    return f"{alias}.{datasets.c.paper_relation.name}->>'{key}'"
