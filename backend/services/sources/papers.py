"""
services/sources/papers.py
--------------------------
The papers a dataset names (bids_dataset_papers links it to bids_papers;
role 'primary': its own paper). Their title, abstract and keywords are
searched in the paper vectors, which hold the dataset's own text too
(services/fulltext/vectors.py). bids_datasets.paper_relation holds whether
a checked paper reports the dataset (services/indexing/dataset_description.py).

Conditions and values are sqlglot expressions (see dataset_text.py).
"""

from __future__ import annotations

from typing import Optional

from sqlglot import exp

from services.fulltext.vectors import (EXACT_FTS_COLUMN, EXACT_PAPER_FTS_COLUMN, FTS_COLUMN,
                                       PAPER_FTS_COLUMN)
from services.schema.tables import dataset_papers, datasets, papers
from services.sources import rows, search_index
from services.sources.expressions import json_text, literal


def _primary(link: str = "dp") -> exp.Condition:
    return exp.column("role", table=link).eq(literal("primary"))


def only_in_papers(query_text: str, forms: Optional[str] = None, *, alias: str = "d") -> exp.Condition:
    """The tsquery *query_text* (with the exact word *forms*) matches a paper
    of the dataset and not the dataset's own text."""
    in_papers = search_index.match_in_forms(query_text, PAPER_FTS_COLUMN, forms, EXACT_PAPER_FTS_COLUMN,
                                            alias=alias)
    in_own_text = search_index.match_in_forms(query_text, FTS_COLUMN, forms, EXACT_FTS_COLUMN, alias=alias)
    return exp.Paren(this=exp.and_(in_papers, exp.not_(in_own_text)))


def has_primary_paper(*, alias: str = "d") -> exp.Exists:
    """The dataset names a paper as its own."""
    return rows.has_row(dataset_papers.name, _primary(), row="dp", alias=alias)


def primary_papers(*what: exp.Expr, condition: Optional[exp.Expr] = None, alias: str = "d") -> exp.Select:
    """SELECT *what* over the dataset's own papers (the link as dp, the paper
    as p), for which *condition* holds."""
    link = exp.column("dataset_id", table="dp").eq(exp.column("id", table=alias))
    found = exp.and_(link, _primary(), *([condition] if condition is not None else []))
    paper = exp.column("id", table="p").eq(exp.column("paper_id", table="dp"))
    return (exp.select(*what).from_(exp.table_(dataset_papers.name, alias="dp"))
            .join(exp.table_(papers.name, alias="p"), on=paper).where(found))


def relation(key: str, *, alias: str = "d") -> exp.Expr:
    """One key of the dataset's checked paper relation, as text ('paper_key',
    'relation', 'shown')."""
    return json_text(exp.column(datasets.c.paper_relation.name, table=alias), key)


def primary_paper_text(ids: str, abstract_chars: int) -> str:
    """SQL text: per dataset of *ids*, the title and the start of the abstract
    of its first own paper."""
    return (
        f"SELECT DISTINCT ON (dp.dataset_id) dp.dataset_id, p.title, left(p.abstract, {abstract_chars}) AS abstract "
        f"FROM {dataset_papers.name} dp JOIN {papers.name} p ON p.id = dp.paper_id "
        f"WHERE dp.role = 'primary' AND dp.dataset_id = ANY({ids}) "
        "ORDER BY dp.dataset_id, dp.position"
    )
