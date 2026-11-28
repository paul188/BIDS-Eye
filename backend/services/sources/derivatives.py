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
from services.sources.values import Wanted, compare


def any_derivative(*, row: str = "dv", alias: str = "d", **wanted: Wanted) -> exp.Exists:
    """The dataset has a derivative whose columns hold what *wanted* says
    (pipeline=OneOf(("fmriprep",)))."""
    condition = exp.and_(*(compare(exp.column(column, table=row), value) for column, value in wanted.items())) \
        if wanted else None
    return rows.has_row(derivatives.name, condition, row=row, alias=alias)
