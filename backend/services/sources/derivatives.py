"""
services/sources/derivatives.py
-------------------------------
The derivatives a dataset ships (bids_derivatives): one row per pipeline
output, such as fmriprep or freesurfer. Conditions are sqlglot expressions
(see dataset_text.py).
"""

from __future__ import annotations

from sqlglot import exp

from services.schema.tables import derivatives
from services.sources import rows
from services.sources.comparisons import Comparison, compare_columns


def any_derivative(*, row: str = "dv", alias: str = "d", **wanted: Comparison) -> exp.Exists:
    """The dataset has a derivative whose columns hold what *wanted* says
    (pipeline=OneOf(("fmriprep",)))."""
    condition = compare_columns(row, **wanted) if wanted else None
    return rows.has_row(derivatives.name, condition, row=row, alias=alias)
