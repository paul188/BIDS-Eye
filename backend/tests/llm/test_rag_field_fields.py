"""RAGField.fields: the fields one RAGField stands for."""

from __future__ import annotations

from preprocess import RAGField
from services.schema.fields import FILE_FIELDS


def test_scan_stands_for_the_file_fields_in_order() -> None:
    # augment writes the scan conditions in this order: datatype, suffix, task.
    assert RAGField.SCAN.fields == (RAGField.DATATYPE, RAGField.SUFFIX, RAGField.TASK)
    assert tuple(f.value for f in RAGField.SCAN.fields) == FILE_FIELDS


def test_other_fields_stand_for_themselves() -> None:
    for field in RAGField:
        if field is not RAGField.SCAN:
            assert field.fields == (field,)
