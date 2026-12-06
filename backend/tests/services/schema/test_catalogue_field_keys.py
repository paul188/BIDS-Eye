"""A CatalogueField and its name are the same dict key and set member."""

from __future__ import annotations

from services.schema.fields import CatalogueField


def test_a_field_finds_the_entry_of_its_name() -> None:
    assert {"task": 1}[CatalogueField.TASK] == 1
    assert {CatalogueField.TASK: 1}["task"] == 1


def test_a_pair_with_the_name_is_in_a_set_of_pairs_with_the_field() -> None:
    assert ("task", "rest") in {(CatalogueField.TASK, "rest")}
    assert "datatype" in frozenset({CatalogueField.DATATYPE})
