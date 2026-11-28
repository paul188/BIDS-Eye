"""
services/sources/participants.py
--------------------------------
The rows of a dataset's participant list (bids_participants), one per
participant.

    participants.has_row(participants.where(sex="female", age=AtLeast(18)))
    participants.has_row(participants.where(sex=RECORDED))

where() says what one participant row must hold, with the values of
sources/values.py; has_row() is the condition that the dataset has such a
row. Both are sqlglot expressions (see dataset_text.py). For what where()
cannot say, has_row() takes any condition on the row (where_sql()).

*row* names the participant row inside a subquery; a query that has several
gives each its own. The string functions below write the same subqueries as
text, for the callers that still build their SQL as text.
"""

from __future__ import annotations

from typing import Optional, Sequence

import sqlglot
from sqlglot import exp

from sql_text import sql_string

from services.schema.tables import participants
from services.sources import rows
from services.sources.values import Wanted, compare

ROW = "uk"   # the alias of a participant row unless the caller names another


# ── Conditions ────────────────────────────────────────────────────────────────

def where(row: str = ROW, /, **wanted: Wanted) -> exp.Condition:
    """What the participant row *row* holds: column=value for each of *wanted*
    (sex="female", age=AtLeast(18), diagnosis=OneOf(("adhd",)), sex=RECORDED)."""
    if not wanted:
        raise ValueError("where() needs at least one column")
    conditions = [compare(exp.column(column, table=row), value) for column, value in wanted.items()]
    return exp.and_(*conditions)


def where_sql(condition_sql: str) -> exp.Expr:
    """A condition on a participant row that where() cannot say, written as SQL."""
    return sqlglot.parse_one(condition_sql, read="postgres")


def has_row(condition: Optional[exp.Expr] = None, *, row: str = ROW, alias: str = "d") -> exp.Exists:
    """The dataset (row *alias*) has a participant row (*row*) for which *condition* holds."""
    link = exp.column("dataset_id", table=row).eq(exp.column("id", table=alias))
    select = (exp.select(exp.Literal.number(1))
              .from_(exp.table_(participants.name, alias=row))
              .where(link if condition is None else exp.and_(link, condition)))
    return exp.Exists(this=select)


# ── The same, as text ─────────────────────────────────────────────────────────


def any_row(alias: str, where: Optional[str] = None, row: str = ROW) -> str:
    """SQL: the dataset has a participant row (for which *where* holds)."""
    return rows.exists(participants.name, row, alias, where)


def recorded(alias: str, column: str, row: str = ROW) -> str:
    """SQL: some participant row of the dataset has a value in *column*."""
    return any_row(alias, f"{row}.{column} IS NOT NULL", row)


def value(alias: str, what: str, where: Optional[str] = None, row: str = ROW) -> str:
    """SQL: the value *what* (an aggregate) over the dataset's participant rows."""
    return rows.value(participants.name, what, row, alias, where)


def row_count(alias: str, row: str = ROW) -> str:
    """SQL: the number of participant rows of the dataset."""
    return value(alias, "COUNT(*)", row=row)


def participant_count(alias: str, where: str, row: str = ROW) -> str:
    """SQL: the number of the dataset's participants for whom *where* holds."""
    return value(alias, f"COUNT(DISTINCT {row}.participant_id)", where, row)


def value_counts(alias: str, column: str, row: str = ROW) -> str:
    """SQL: a JSON object, each value of *column* among the dataset's
    participants with how many rows have it; NULL when none has one."""
    rows_with = rows.select(participants.name, f"{row}.{column} AS v, count(*) AS n", row, alias,
                            f"NULLIF(btrim({row}.{column}), '') IS NOT NULL")
    return f"(SELECT jsonb_object_agg(g.v, g.n) FROM ({rows_with} GROUP BY 1) g)"


def group_label_in(row: str, keys: Sequence[str], labels: Sequence[str]) -> str:
    """SQL: a group column of the participant row *row* (one of *keys*, any
    case) holds one of *labels* (lower case)."""
    # extra is JSON null for rows without extra columns: only an object has keys.
    columns = f"CASE WHEN JSON_TYPEOF({row}.extra) = 'object' THEN {row}.extra END"
    return (f"EXISTS(SELECT 1 FROM JSON_EACH_TEXT({columns}) AS cohort_g "
            f"WHERE LOWER(cohort_g.key) IN ({_listed(keys)}) "
            f"AND LOWER(BTRIM(cohort_g.value)) IN ({_listed(labels)}))")


def _listed(values: Sequence[str]) -> str:
    return ", ".join(sql_string(value) for value in values)
