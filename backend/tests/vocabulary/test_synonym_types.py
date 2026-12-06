"""Every synonym carries a type (backend/vocabulary/SYNONYM_TYPES.md), no weight.

The types were judged one name at a time; a weight, an untyped dict or a type
outside 0-6 means an edit bypassed that (a tool still writing weights, a
hand-added synonym).
"""
from __future__ import annotations

import pytest
import yaml

from vocabulary.concepts import yaml_to_llamaindex as kb
from vocabulary.vocabulary_lists import LISTS_DIR as VOCABULARY
FILES = ["value_mappings.yaml", "cognitive_atlas_constructs.yaml"]


@pytest.mark.parametrize("name", FILES)
def test_every_synonym_has_a_type_and_no_weight(name: str) -> None:
    data = yaml.safe_load((VOCABULARY / name).read_text())
    bad = []
    for column, entries in data.items():
        if not isinstance(entries, dict):
            continue
        for key, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            for synonym in entry.get("synonyms") or []:
                if isinstance(synonym, str):
                    continue          # a plain string is exact (type 1)
                if "weight" in synonym or synonym.get("type") not in range(7):
                    bad.append(f"{column}.{key}: {synonym}")
    assert not bad, f"{len(bad)} synonyms without a valid type, e.g. {bad[:5]}"


def test_the_loader_reads_types() -> None:
    assert kb._extract_synonyms([{"term": "MDD", "type": 2}, "major depression"]) == [
        ("MDD", kb.ABBREVIATION), ("major depression", kb.EXACT)]
    with pytest.raises(ValueError, match="not 0-6"):
        kb._extract_synonyms([{"term": "x", "type": 9}])
