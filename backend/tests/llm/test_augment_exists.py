"""fields.base.exists: one EXISTS per table, from the fields' .stored."""

from __future__ import annotations

import pytest

from preprocess.fields.base import exists as _exists
from services.schema.fields import CatalogueField


def test_fields_of_one_table_share_one_exists() -> None:
    fields = [CatalogueField.DATATYPE, CatalogueField.SUFFIX, CatalogueField.TASK]
    assert _exists(fields, "o2.task = 'rest'") == (
        "EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id AND o2.task = 'rest')"
    )


def test_fields_of_different_tables_are_refused() -> None:
    # A diagnosis is a participant row, a task a file row: one EXISTS cannot hold both.
    with pytest.raises(ValueError, match="not stored in one table"):
        _exists([CatalogueField.DIAGNOSIS, CatalogueField.TASK], "true")


def test_dataset_row_columns_are_refused() -> None:
    # Authors are a column of bids_datasets d: an EXISTS over it would link d to itself.
    with pytest.raises(ValueError, match="columns of the dataset row"):
        _exists([CatalogueField.AUTHOR], "true")
