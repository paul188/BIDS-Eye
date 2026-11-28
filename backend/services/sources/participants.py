"""
services/sources/participants.py
--------------------------------
The rows of a dataset's participant list (bids_participants), one per
participant.
"""

from __future__ import annotations

from services.schema.tables import participants

_ROW = "uk"   # alias of a participant row inside these subqueries


def recorded(alias: str, column: str) -> str:
    """SQL: some participant row of the dataset has a value in *column*."""
    return (f"EXISTS(SELECT 1 FROM {participants.name} AS {_ROW} WHERE {_ROW}.dataset_id = {alias}.id "
            f"AND {_ROW}.{column} IS NOT NULL)")
