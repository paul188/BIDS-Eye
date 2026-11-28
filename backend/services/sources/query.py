"""
services/sources/query.py
-------------------------
Rendering and running a condition the source modules built (a sqlglot
expression). A condition is rendered once, by whoever builds the query, and
always here, so a condition run alone is the same SQL as inside a search.
"""

from __future__ import annotations

from typing import List
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlglot import exp

from services.schema.tables import datasets as _datasets


def sql(node: exp.Expr) -> str:
    """The Postgres SQL of *node*. Function names stay as written
    ("to_tsquery"), as the readers of the generated SQL know them."""
    return node.sql(dialect="postgres", normalize_functions=False)


def select_datasets(condition: exp.Expr, alias: str = "d") -> exp.Select:
    """SELECT of the ids of the datasets (row *alias*) for which *condition* holds."""
    return (exp.select(exp.column("id", table=alias))
            .from_(exp.table_(_datasets.name, alias=alias))
            .where(condition))


async def datasets(session: AsyncSession, condition: exp.Expr, alias: str = "d") -> List[UUID]:
    """The ids of the datasets for which *condition* holds."""
    rows = await session.execute(text(sql(select_datasets(condition, alias))))
    return [row[0] for row in rows]


async def count(session: AsyncSession, condition: exp.Expr, alias: str = "d") -> int:
    """How many datasets *condition* holds for."""
    counted = exp.select(exp.Count(this=exp.Star())).from_(select_datasets(condition, alias).subquery("matched"))
    return int((await session.execute(text(sql(counted)))).scalar_one())
