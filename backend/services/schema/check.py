"""
services/schema/check.py
------------------------
The startup check that the database has what services/schema/tables.py
declares.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import Column, Table, bindparam, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from services.schema import tables
from services.switches import Switch


class MissingSchemaError(Exception):
    """The database lacks a table or column that a migration creates, or has
    it with another type: `alembic upgrade head` has not run.

    Raised by check_schema at startup and not caught there: the backend does
    not start until the migration ran. The indexing runs
    (services/indexing/readme_profile_runner.py, text_embeddings.py) call
    check_schema for the tables they write; their backfill scripts catch it
    and exit 2.
    """


async def check_schema(connection: AsyncConnection | AsyncSession,
                       declared: Sequence[Table] = tables.MIGRATED_TABLES) -> None:
    """Raise MissingSchemaError when the database lacks a column of the
    *declared* tables, or has one with another type. Startup checks every
    table; an indexing run passes the ones it writes.

    Tables and columns that name a flag (tables.FLAG) are needed only while
    that flag is on.
    """
    rows = await connection.execute(
        text("SELECT table_name, column_name, CASE data_type "
             # PostgreSQL's name of an array type, e.g. 'real[]' (udt_name is '_float4').
             "WHEN 'ARRAY' THEN udt_name::text::regtype::text "
             "WHEN 'character varying' THEN 'text' ELSE data_type END "
             "FROM information_schema.columns "
             "WHERE table_schema = current_schema() AND table_name IN :names")
        .bindparams(bindparam("names", expanding=True)),
        {"names": [table.name for table in declared]})
    present = {(table_name, column_name): type_ for table_name, column_name, type_ in rows}
    missing: list[str] = []
    mistyped: list[str] = []
    for table in declared:
        if not _needed(table.info):
            continue
        for column in table.columns:
            migration = column.info.get(tables.MIGRATION) or table.info.get(tables.MIGRATION)
            if migration is None:
                continue  # a column of BIDS-SQL's own model
            if not _needed(column.info):
                continue
            found = present.get((table.name, column.name))
            if found is None:
                missing.append(f"{table.name}.{column.name} (revision {migration})")
            elif found != sql_type(column):
                mistyped.append(f"{table.name}.{column.name} is {found}, "
                                f"declared {sql_type(column)} (revision {migration})")
    if missing:
        raise MissingSchemaError(
            "The database lacks " + ", ".join(missing)
            + ". Run `alembic upgrade head` in backend/, or switch off the setting that needs them.")
    if mistyped:
        raise MissingSchemaError("Columns with another type than tables.py declares: "
                                 + ", ".join(mistyped) + ".")


def sql_type(column: Column[Any]) -> str:
    """The declared type of *column* as PostgreSQL names it, e.g. 'double precision'."""
    return column.type.compile(dialect=postgresql.dialect()).lower()


def _needed(info: Mapping[str, object]) -> bool:
    flag = info.get(tables.FLAG)
    return flag is None or Switch(str(flag)).is_on()
