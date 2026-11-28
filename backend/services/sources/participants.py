"""
services/sources/participants.py
--------------------------------
The rows of a dataset's participant list (bids_participants), one per
participant. *row* names the participant row inside a subquery; a query
that has several gives each its own, and the conditions passed in use it.
"""

from __future__ import annotations

from typing import Optional, Sequence

from sql_text import sql_string

from services.schema.tables import participants
from services.sources import rows

ROW = "uk"   # the alias of a participant row unless the caller names another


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
