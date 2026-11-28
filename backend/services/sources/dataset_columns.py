"""
services/sources/dataset_columns.py
-----------------------------------
A dataset's own columns on bids_datasets: age range, subject count, labels.
"""

from __future__ import annotations


def recorded(alias: str, *columns: str) -> str:
    """SQL: the dataset has a value in one of *columns*."""
    return " OR ".join(f"{alias}.{column} IS NOT NULL" for column in columns)


def value(alias: str, column: str, default: str) -> str:
    """SQL: the dataset's value in *column*, *default* (SQL) where it has none."""
    return f"COALESCE({alias}.{column}, {default})"
