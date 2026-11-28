"""
services/sources/rows.py
------------------------
The tables with rows that belong to one dataset through dataset_id: its
participants, files, derivatives, sites, papers. A subquery over one of them
for the dataset row *dataset* of the outer query; *row* is the alias of the
table's row inside it, which every condition passed in uses.

Written as the generated SQL and the model's examples write it:
"EXISTS (SELECT 1 FROM bids_participants p WHERE p.dataset_id = d.id AND …)".
"""

from __future__ import annotations

from typing import Optional


def select(table: str, what: str, row: str, dataset: str = "d", where: Optional[str] = None) -> str:
    """SQL: SELECT *what* over the dataset's rows of *table* (for which *where* holds)."""
    condition = f" AND {where}" if where else ""
    return f"SELECT {what} FROM {table} {row} WHERE {row}.dataset_id = {dataset}.id{condition}"


def exists(table: str, row: str, dataset: str = "d", where: Optional[str] = None) -> str:
    """SQL: the dataset has a row in *table* (for which *where* holds)."""
    return f"EXISTS ({select(table, '1', row, dataset, where)})"


def value(table: str, what: str, row: str, dataset: str = "d", where: Optional[str] = None) -> str:
    """SQL: the one value *what* (an aggregate) over the dataset's rows of *table*."""
    return f"({select(table, what, row, dataset, where)})"
