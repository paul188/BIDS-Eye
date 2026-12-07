"""Every word in a vocabulary list loads as text.

YAML reads an unquoted on, off, yes or no as true or false: "on" in a word
list became "true" and was never matched. Such a word must be quoted ('on').
value_mappings.yaml is checked by its own loader.
"""
from __future__ import annotations

import pytest
import yaml

from vocabulary.words import describing_words

_FOLDER = describing_words._WORDS_PATH.parent
_FILES = sorted(p for p in _FOLDER.glob("*.yaml") if p.name != "value_mappings.yaml")


def _not_text(value, path: str, found: list) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                found.append(f"{path}: key {key!r}")
            _not_text(item, f"{path}.{key}", found)
    elif isinstance(value, list):
        found.extend(f"{path}: {item!r}" for item in value if isinstance(item, (bool, type(None))))
        for item in value:
            if isinstance(item, (dict, list)):
                _not_text(item, path, found)


@pytest.mark.parametrize("path", _FILES, ids=lambda p: p.name)
def test_list_words_are_text(path) -> None:
    found: list = []
    _not_text(yaml.safe_load(path.read_text(encoding="utf-8")), path.name, found)
    assert found == []
