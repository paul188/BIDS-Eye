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
from sqlglot.dialects.postgres import Postgres

from services.schema.tables import datasets as _datasets


class Written(Postgres):
    """Postgres as the filter lines and the prompt examples write it: the
    SQL model copies these conditions, so they read like its own SQL."""

    class Generator(Postgres.Generator):  # type: ignore[valid-type, misc]  # sqlglot types it as a variable
        def exists_sql(self, expression: exp.Exists) -> str:
            return f"EXISTS {self.wrap(expression)}"

        def table_sql(self, expression: exp.Table, sep: str = " ") -> str:
            return super().table_sql(expression, sep=" ")

        def not_sql(self, expression: exp.Not) -> str:
            negated = expression.this
            if isinstance(negated, exp.Is):
                return f"{self.sql(negated, 'this')} IS NOT {self.sql(negated, 'expression')}"
            if isinstance(negated, (exp.RegexpILike, exp.RegexpLike)):
                operator = "!~*" if isinstance(negated, exp.RegexpILike) else "!~"
                return f"{self.sql(negated, 'this')} {operator} {self.sql(negated, 'expression')}"
            return super().not_sql(expression)


def sql(node: exp.Expr) -> str:
    """The Postgres SQL of *node*. Function names stay as written
    ("to_tsquery"), as the readers of the generated SQL know them."""
    return node.sql(dialect="postgres", normalize_functions=False)


def written(node: exp.Expr) -> str:
    """*node* as the filter lines show it to the SQL model (Written)."""
    return node.sql(dialect=Written, normalize_functions=False)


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
