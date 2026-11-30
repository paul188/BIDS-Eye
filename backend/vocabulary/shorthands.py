"""
backend/vocabulary/shorthands.py
-----------------
What a shorthand stands for, from two hand-kept lists:

  shorthands.yaml            written-out forms ("ERP" → "event-related potential")
  diagnosis_shorthands.yaml  diagnosis codes ("HD" → huntington_disease)

A shorthand ("ERP", "CEST") is searched as typed; what it stands for is
listed, not asked from the language model. The written-out forms are searched
as its other words (backend/llm/preprocess/topics.py); the diagnosis codes
are what a diagnosis shorthand resolves to (backend/vocabulary/retriever.py).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import yaml

_PATH = Path(__file__).with_name("shorthands.yaml")
_DIAGNOSIS_PATH = Path(__file__).with_name("diagnosis_shorthands.yaml")


def _read(path: Path) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return {str(key).strip().lower(): [str(form).strip() for form in forms or [] if str(form).strip()]
            for key, forms in raw.items()}


@lru_cache(maxsize=1)
def _listing() -> Dict[str, List[str]]:
    return _read(_PATH)


@lru_cache(maxsize=1)
def _diagnosis_listing() -> Dict[str, List[str]]:
    return _read(_DIAGNOSIS_PATH)


def written_out(term: str) -> List[str]:
    """Every listed written-out form of *term*; [] for a shorthand that has no entry."""
    return list(_listing().get((term or "").strip().lower(), []))


def diagnosis_codes(term: str) -> List[str]:
    """Every diagnosis code diagnosis_shorthands.yaml lists for *term*; [] when it has no entry."""
    return list(_diagnosis_listing().get((term or "").strip().lower(), []))


@lru_cache(maxsize=1)
def _diagnosis_by_code() -> Dict[str, List[str]]:
    by_code: Dict[str, List[str]] = {}
    for shorthand, codes in _diagnosis_listing().items():
        for code in codes:
            by_code.setdefault(code, []).append(shorthand)
    return by_code


def shorthands_of_diagnosis(code: str) -> List[str]:
    """The shorthands diagnosis_shorthands.yaml lists for *code*, lower-cased ("psp")."""
    return list(_diagnosis_by_code().get(code, []))


def listed() -> List[str]:
    """The shorthands of shorthands.yaml, lower-cased."""
    return sorted(_listing())
