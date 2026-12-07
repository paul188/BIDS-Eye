"""Preprocessing pipelines a request may name (lists/pipelines.yaml)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import yaml

from vocabulary.vocabulary_lists import LISTS_DIR

_PATH = LISTS_DIR / "pipelines.yaml"


@dataclass(frozen=True)
class PipelineWords:
    named: Dict[str, Tuple[str, ...]]        # request word -> stored pipeline names
    preprocessed_words: frozenset            # "preprocessed" without a pipeline
    preprocessed_pipelines: Tuple[str, ...]  # the stored names those words accept
    filler: frozenset                        # words around a pipeline name


def _load() -> PipelineWords:
    with _PATH.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return PipelineWords(
        named={str(word): tuple(str(n) for n in names) for word, names in data["named"].items()},
        preprocessed_words=frozenset(str(w) for w in data["preprocessed_words"]),
        preprocessed_pipelines=tuple(str(n) for n in data["preprocessed_pipelines"]),
        filler=frozenset(str(w) for w in data["filler"]),
    )


PIPELINE_WORDS = _load()
