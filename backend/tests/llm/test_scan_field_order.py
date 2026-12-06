"""FIELD_ORDER: the file fields a scan term is looked up in."""

from __future__ import annotations

from preprocess.resolve.fields.scans import FIELD_ORDER
from services.schema.fields import FILE_FIELDS, CatalogueField


def test_scan_fields_are_the_file_fields_in_order() -> None:
    # augment writes the scan conditions in this order: datatype, suffix, task.
    assert FIELD_ORDER == (CatalogueField.DATATYPE, CatalogueField.SUFFIX, CatalogueField.TASK)
    assert tuple(f.value for f in FIELD_ORDER) == FILE_FIELDS
