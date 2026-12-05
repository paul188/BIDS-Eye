"""
services/sources/participants.py
--------------------------------
The rows of a dataset's participant list (bids_participants), one per
participant.

    participants.has_row(compare_columns(participants.ROW, sex="female", age=AtLeast(18)))
    participants.has_row(compare_columns(participants.ROW, sex=RECORDED))
    participants.participant_count(compare_columns("p", diagnosis=OneOf(("adhd",))), row="p")

compare_columns() (sources/comparisons.py) says what one participant row must
hold; the functions here are conditions and values over such rows. All are
sqlglot expressions (see dataset_text.py). For what compare_columns() cannot
say, where_sql() takes a condition on the row written as SQL.

*row* names the participant row inside a subquery; a query that has several
gives each its own. any_row_text() and recorded_text() write the same as
text, for the filter and hint lines the model reads.
"""

from __future__ import annotations

from typing import Optional, Sequence

import sqlglot
from sqlglot import exp

from services.schema.tables import participants
from services.sources import rows
from services.sources.expressions import literal

ROW = "uk"   # the alias of a participant row unless the caller names another


# ── Conditions ────────────────────────────────────────────────────────────────

def where_sql(condition_sql: str) -> exp.Expr:
    """A condition on a participant row that compare_columns() cannot say, written as SQL."""
    return sqlglot.parse_one(condition_sql, read="postgres")


def has_row(condition: Optional[exp.Expr] = None, *, row: str = ROW, alias: str = "d") -> exp.Exists:
    """The dataset (row *alias*) has a participant row (*row*) for which *condition* holds."""
    return rows.has_row(participants.name, condition, row=row, alias=alias)


def value_of(what: exp.Expr, condition: Optional[exp.Expr] = None, *, row: str = ROW,
             alias: str = "d") -> exp.Subquery:
    """The value *what* (an aggregate) over the dataset's participant rows."""
    return rows.value_of(participants.name, what, condition, row=row, alias=alias)


def row_count(*, row: str = ROW, alias: str = "d") -> exp.Subquery:
    """The number of participant rows of the dataset."""
    return value_of(exp.Count(this=exp.Star()), row=row, alias=alias)


def participant_count(condition: exp.Expr, *, row: str = ROW, alias: str = "d") -> exp.Subquery:
    """The number of the dataset's participants for whom *condition* holds."""
    distinct = exp.Count(this=exp.Distinct(expressions=[exp.column("participant_id", table=row)]))
    return value_of(distinct, condition, row=row, alias=alias)


def value_counts(column: str, *, row: str = ROW, alias: str = "d") -> exp.Subquery:
    """A JSON object: each value of *column* among the dataset's participants,
    with how many rows have it; NULL when none has one."""
    value = exp.column(column, table=row)
    filled = exp.not_(exp.Nullif(this=exp.Anonymous(this="btrim", expressions=[value.copy()]),
                                 expression=exp.Literal.string("")).is_(exp.null()))
    grouped = (rows.select_rows(participants.name, value.copy().as_("v"), filled, row=row, alias=alias)
               .select(exp.Count(this=exp.Star()).as_("n")).group_by(exp.Literal.number(1)))
    aggregate = exp.Anonymous(this="jsonb_object_agg", expressions=[exp.column("v", table="g"),
                                                                    exp.column("n", table="g")])
    return exp.select(aggregate).from_(grouped.subquery("g")).subquery()


def group_label_in(row: str, keys: Sequence[str], labels: Sequence[str]) -> exp.Exists:
    """A group column of the participant row *row* (one of *keys*, any case)
    holds one of *labels* (lower case)."""
    extra = exp.column("extra", table=row)
    # extra is JSON null for rows without extra columns: only an object has keys.
    is_object = exp.Anonymous(this="JSON_TYPEOF", expressions=[extra.copy()]).eq(exp.Literal.string("object"))
    columns = exp.Case(ifs=[exp.If(this=is_object, true=extra.copy())])
    pairs = exp.Anonymous(this="JSON_EACH_TEXT", expressions=[columns])
    key = exp.Lower(this=exp.column("key", table="cohort_g"))
    value = exp.Lower(this=exp.Anonymous(this="BTRIM", expressions=[exp.column("value", table="cohort_g")]))
    # A function in FROM is a Table with an alias, as the parser builds it.
    each = exp.Table(this=pairs, alias=exp.TableAlias(this=exp.to_identifier("cohort_g")))
    select = (exp.select(exp.Literal.number(1)).from_(each)
              .where(exp.and_(key.isin(*map(literal, keys)), value.isin(*map(literal, labels)))))
    return exp.Exists(this=select)


# ── As the model reads it ─────────────────────────────────────────────────────

def any_row_text(alias: str, where: Optional[str] = None, row: str = ROW) -> str:
    """SQL text: the dataset has a participant row (for which *where* holds)."""
    return rows.exists(participants.name, row, alias, where)


def recorded_text(alias: str, column: str, row: str = ROW) -> str:
    """SQL text: some participant row of the dataset has a value in *column*."""
    return any_row_text(alias, f"{row}.{column} IS NOT NULL", row)


def column_names(ids: str) -> str:
    """SQL text: per dataset of *ids* (an array SQL or bind parameter), the
    participants.tsv columns kept in extra (all but the standard ones)."""
    extra = participants.c.extra.name
    return (
        f"SELECT p.dataset_id, array_agg(DISTINCT k.name) AS columns FROM {participants.name} p "
        f"CROSS JOIN LATERAL json_object_keys(CASE WHEN json_typeof(p.{extra}) = 'object' "
        f"THEN p.{extra} ELSE '{{}}'::json END) AS k(name) "
        f"WHERE p.dataset_id = ANY({ids}) GROUP BY p.dataset_id"
    )
