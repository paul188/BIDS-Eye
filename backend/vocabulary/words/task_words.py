"""Words around a task name that do not change which task it is (lists/task_words.yaml).

    request_scaffold    "task", "paradigm", "assessment": stripped from a
                        request term and tried after its core (retriever.py)
    reference_scaffold  every form stripped from a reference name
                        (reference_vocabulary.py)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import yaml

from vocabulary.vocabulary_lists import LISTS_DIR

_PATH = LISTS_DIR / "task_words.yaml"


@dataclass(frozen=True)
class TaskWords:
    request_scaffold: Tuple[str, ...]     # in file order
    reference_scaffold: Tuple[str, ...]


def _load() -> TaskWords:
    with _PATH.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return TaskWords(*(tuple(str(w).lower() for w in data[name])
                       for name in TaskWords.__dataclass_fields__))


TASK_WORDS = _load()
