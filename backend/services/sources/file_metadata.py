"""
services/sources/file_metadata.py
---------------------------------
A dataset's files (bids_objects, one row per file) and their sidecar values
(other_entities: MagneticFieldStrength, Manufacturer, …), and the summary of
the files per dataset (bids_dataset_facets).

    file_metadata.any_file(compare_columns("o2", task="rest"), row="o2")
    file_metadata.key_recorded("MagneticFieldStrength")
    file_metadata.subject_count()

Conditions and values are sqlglot expressions (see dataset_text.py).
any_file_text() writes a file subquery as text, for the filter lines the
model reads; summary() is the re-ranker's job query, as text.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from sqlglot import exp

from services.schema.fields import FILE_FIELDS
from services.schema.tables import dataset_facets, objects, sidecar_values
from services.sources import query, rows
from services.sources.comparisons import RECORDED, compare
from services.sources.expressions import json_text, literal

_ROW = "uk"   # alias of a file row inside these subqueries
SIDECAR_COLUMN = objects.c.other_entities.name


# ── Conditions ────────────────────────────────────────────────────────────────

def any_file(condition: Optional[exp.Expr] = None, *, row: str = _ROW, alias: str = "d") -> exp.Exists:
    """The dataset has a file for which *condition* holds."""
    return rows.has_row(objects.name, condition, row=row, alias=alias)


def files_join(*, row: str = "o", alias: str = "d") -> exp.Join:
    """The LEFT JOIN of the dataset's files that name a subject, as the
    generated query has it."""
    on = exp.and_(exp.column("dataset_id", table=row).eq(exp.column("id", table=alias)),
                  compare(exp.column("subject", table=row), RECORDED))
    return exp.Join(this=exp.table_(objects.name, alias=row), side="LEFT", on=on)


def sidecar_value(sidecars: exp.Expr, keys: Sequence[str]) -> exp.Expr:
    """The value in *sidecars* (a file row's other_entities) under the first of *keys* it has."""
    values = [json_text(sidecars.copy(), key) for key in keys]
    return values[0] if len(values) == 1 else exp.Coalesce(this=values[0], expressions=values[1:])


def sidecar_text(row: str, keys: Sequence[str]) -> exp.Expr:
    """The value under the first of the sidecar *keys* the file *row* has, as text."""
    return sidecar_value(exp.column(SIDECAR_COLUMN, table=row), keys)


def sidecar_number(row: str, key: str) -> exp.Expr:
    """The value under the sidecar *key* of the file *row*, as a number. A plain
    cast: the SQL rewriter guards it (a value such as 'n/a' does not match), in
    the expression the sidecar indexes are built on."""
    return exp.cast(sidecar_text(row, (key,)), exp.DataType.build("DOUBLE PRECISION"))


def radionuclide_is(value: exp.Expr, element: str, mass: int) -> exp.Condition:
    """*value* names the isotope in one of the forms sidecars use: 'C11',
    'C-11', '11C' or '[11C]'."""
    element = element.lower()
    return exp.RegexpILike(this=value, expression=exp.Literal.string(f"({element}-?{mass}|{mass}{element})"))


def key_recorded(*keys: str, alias: str = "d") -> exp.Exists:
    """Some file of the dataset has a value under one of the sidecar *keys*."""
    value = sidecar_value(exp.column(SIDECAR_COLUMN, table=_ROW), keys)
    filled = exp.not_(exp.Nullif(this=exp.Trim(this=value), expression=exp.Literal.string("")).is_(exp.null()))
    return any_file(filled, alias=alias)


def subject_count(*, row: str = _ROW, alias: str = "d") -> exp.Subquery:
    """The number of subjects the dataset's files name."""
    subject = exp.column("subject", table=row)
    distinct = exp.Count(this=exp.Distinct(expressions=[subject]))
    return rows.value_of(objects.name, distinct, compare(subject.copy(), RECORDED), row=row, alias=alias)


def distinct_values(column: str, *, row: str = _ROW, alias: str = "d") -> exp.Subquery:
    """The distinct values of the file column *column* (datatype, task) as an array."""
    value = exp.column(column, table=row)
    aggregate = exp.ArrayAgg(this=exp.Distinct(expressions=[value]))
    return rows.value_of(objects.name, aggregate, compare(value.copy(), RECORDED), row=row, alias=alias)


def subjects_with_fewer_sessions(sessions: int, *, row: str = "s") -> exp.Select:
    """SELECT of the datasets with a subject that has fewer than *sessions*
    sessions. One grouped subquery over the table: a per-dataset GROUP BY ran
    into the 300 s limit."""
    fewer = exp.LT(this=exp.Count(this=exp.Distinct(expressions=[exp.column("session", table=row)])),
                   expression=literal(int(sessions)))
    return (exp.select(exp.column("dataset_id", table=row)).from_(exp.table_(objects.name, alias=row))
            .where(compare(exp.column("subject", table=row), RECORDED))
            .group_by(exp.column("dataset_id", table=row), exp.column("subject", table=row))
            .having(fewer))


@dataclass(frozen=True)
class DatasetIds:
    """The datasets with some files."""
    select: exp.Select   # SELECT of their ids
    # (name, SELECT): the WITH query *select* reads, computed once; None: none.
    cte: Optional[Tuple[str, exp.Select]] = None


def _cte_name(select: exp.Select) -> str:
    """A stable name for a WITH query; the same lookup in two conditions is one."""
    return "_qf_sidecar_" + hashlib.sha256(query.sql(select).encode()).hexdigest()[:10]


def datasets_with_files(row: str, conditions: Sequence[exp.Expr],
                        columns: Optional[set] = None) -> DatasetIds:
    """The datasets with a file for which all *conditions* hold. *row* is the
    alias the conditions give the file row.

    *columns*: the file columns the conditions read. When they are all in
    the facets summary (datatype, suffix, task), it is read instead of the
    files: 20,926 rows instead of ~1M (the same summary the executed SQL
    uses, services/translate/sql_rewriter.py).
    """
    where_all = exp.and_(*(exp.Paren(this=condition.copy()) for condition in conditions))
    dataset_id = exp.column("dataset_id", table=row)
    if columns is not None:
        if columns <= set(FILE_FIELDS):
            return DatasetIds(exp.select(dataset_id).from_(exp.table_(dataset_facets.name, alias=row))
                              .where(where_all))
    select = exp.select(dataset_id).distinct().from_(exp.table_(objects.name, alias=row)).where(where_all)
    name = _cte_name(select)
    return DatasetIds(exp.select("dataset_id").from_(name), (name, select))


# ── As text ───────────────────────────────────────────────────────────────────

def any_file_text(alias: str, where: str, row: str = _ROW) -> str:
    """SQL text: the dataset has a file for which *where* holds, as the model reads it."""
    return rows.exists(objects.name, row, alias, where)


def summary(ids: str, tasks: int) -> str:
    """SQL: per dataset of *ids* (an array SQL or bind parameter): its datatypes,
    up to *tasks* tasks, and the number of subjects its files name."""
    return f"""
    SELECT o.dataset_id,
           array_agg(DISTINCT o.datatype) FILTER (WHERE o.datatype IS NOT NULL) AS datatypes,
           (array_agg(DISTINCT o.task) FILTER (WHERE o.task IS NOT NULL))[1:{tasks}] AS tasks,
           count(DISTINCT o.subject) AS subjects
    FROM {objects.name} o
    WHERE o.dataset_id = ANY({ids})
    GROUP BY o.dataset_id
"""


def file_kinds(ids: str) -> str:
    """SQL text: per dataset of *ids*, the suffix codes of its files (bids_dataset_facets)."""
    return (
        f"SELECT f.dataset_id, array_agg(DISTINCT f.suffix) AS suffixes FROM {dataset_facets.name} f "
        f"WHERE f.dataset_id = ANY({ids}) AND f.suffix IS NOT NULL AND f.suffix <> '' "
        "GROUP BY f.dataset_id"
    )


def recorded_settings(ids: str, keys: str, values: int) -> str:
    """SQL text: per dataset of *ids* and sidecar key of *keys*, up to *values*
    of its recorded values (bids_sidecar_values)."""
    return (
        f"SELECT s.dataset_id, s.key, (array_agg(DISTINCT s.value ORDER BY s.value))[1:{values}] AS vals "
        f"FROM {sidecar_values.name} s WHERE s.dataset_id = ANY({ids}) AND s.key = ANY({keys}) "
        "GROUP BY s.dataset_id, s.key"
    )
