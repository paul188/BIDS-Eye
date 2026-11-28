"""
services/sources/derivatives.py
-------------------------------
The derivatives a dataset ships (bids_derivatives): one row per pipeline
output, such as fmriprep or freesurfer.
"""

from __future__ import annotations

from typing import Optional

from services.schema.tables import derivatives
from services.sources import rows


def any_derivative(alias: str, where: Optional[str] = None, row: str = "dv") -> str:
    """SQL: the dataset has a derivative (for which *where* holds)."""
    return rows.exists(derivatives.name, row, alias, where)
