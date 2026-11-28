"""
services/sources/file_metadata.py
---------------------------------
A dataset's files (bids_objects, one row per file) and their sidecar values
(other_entities: MagneticFieldStrength, Manufacturer, …), and the summary of
the files per dataset (bids_dataset_facets).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from sql_text import sql_string

from services.schema.tables import objects
from services.sources import rows

_ROW = "uk"   # alias of a file row inside these subqueries
SIDECAR_COLUMN = objects.c.other_entities.name


def any_file(alias: str, where: Optional[str] = None, row: str = _ROW) -> str:
    """SQL: the dataset has a file (for which *where* holds)."""
    return rows.exists(objects.name, row, alias, where)


def joined(alias: str, row: str = "o") -> str:
    """SQL: the LEFT JOIN of the dataset's files that name a subject, as the
    generated query has it."""
    return f"LEFT JOIN {objects.name} {row} ON {row}.dataset_id = {alias}.id AND {row}.subject IS NOT NULL"


def sidecar_value(sidecars: str, keys: Sequence[str]) -> str:
    """SQL: the value in *sidecars* (a file row's other_entities, "o.other_entities")
    under the first of *keys* it has."""
    values = [f"{sidecars} ->> {sql_string(key)}" for key in keys]
    return values[0] if len(values) == 1 else f"COALESCE({', '.join(values)})"


def key_recorded(alias: str, key: str) -> str:
    """SQL: some file of the dataset has a value for the sidecar *key*."""
    return any_file(alias, f"NULLIF(TRIM({sidecar_value(f'{_ROW}.{SIDECAR_COLUMN}', [key])}), '') IS NOT NULL")


def subject_count(alias: str, row: str = _ROW) -> str:
    """SQL: the number of subjects the dataset's files name."""
    return rows.value(objects.name, f"COUNT(DISTINCT {row}.subject)", row, alias,
                      f"{row}.subject IS NOT NULL")


def values(alias: str, column: str, row: str = _ROW) -> str:
    """SQL: the distinct values of the file column *column* (datatype, task) as an array."""
    return rows.value(objects.name, f"array_agg(DISTINCT {row}.{column})", row, alias,
                      f"{row}.{column} IS NOT NULL")


def subjects_with_fewer_sessions(sessions: int, row: str = "s") -> str:
    """SQL: SELECT of the datasets with a subject that has fewer than
    *sessions* sessions. One grouped subquery over the table: a per-dataset
    GROUP BY ran into the 300 s limit."""
    return (f"SELECT {row}.dataset_id FROM {objects.name} {row} WHERE {row}.subject IS NOT NULL "
            f"GROUP BY {row}.dataset_id, {row}.subject HAVING COUNT(DISTINCT {row}.session) < {int(sessions)}")


@dataclass(frozen=True)
class DatasetIds:
    """The datasets with some files."""
    select: str   # SQL: SELECT of their ids
    # (name, SELECT): the WITH query *select* reads, computed once; None: none.
    cte: Optional[Tuple[str, str]] = None


def _cte_name(select_sql: str) -> str:
    """A stable name for a WITH query; the same lookup in two conditions is one."""
    return "_qf_sidecar_" + hashlib.sha256(select_sql.encode()).hexdigest()[:10]


def datasets_with_files(row: str, conditions: Sequence[str],
                        columns: Optional[set] = None) -> DatasetIds:
    """The datasets with a file for which all *conditions* hold. *row* is the
    alias the conditions give the file row.

    *columns*: the file columns the conditions read. When they are all in
    the facets summary (datatype, suffix, task), it is read instead of the
    files: 20,926 rows instead of ~1M (the same summary the executed SQL
    uses, services/translate/sql_rewriter.py).
    """
    where = " AND ".join(f"({condition})" for condition in conditions)
    if columns is not None:
        try:
            from services.database_stats.database_stats import DatabaseStats, database_stats
            from services.schema.tables import dataset_facets
            facets = database_stats.summaries.facets
        except ImportError:  # pragma: no cover
            facets = False
        if facets and columns <= set(DatabaseStats.FACET_FIELDS):
            return DatasetIds(f"SELECT {row}.dataset_id FROM {dataset_facets.name} AS {row} WHERE {where}")
    select = f"SELECT DISTINCT {row}.dataset_id FROM {objects.name} AS {row} WHERE {where}"
    name = _cte_name(select)
    return DatasetIds(f"SELECT dataset_id FROM {name}", (name, select))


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
