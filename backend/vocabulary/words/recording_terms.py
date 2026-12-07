"""Terms that name a kind of recording (lists/recording_terms.yaml).

    recording_kinds        "fmri", "eeg", "t1w": single words
    around_recording       "task", "data", "images": filler around them
    modality_terms         whole terms that only name a modality ("fmri scan")
    generic_imaging_terms  "brain imaging", "neuroimaging data"
    around_file_format     "files", "format", "ending": filler around a file format

Without the file every list is empty.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence

import yaml

from vocabulary.vocabulary_lists import LISTS_DIR

log = logging.getLogger(__name__)

_PATH = LISTS_DIR / "recording_terms.yaml"


@dataclass(frozen=True)
class RecordingTerms:
    recording_kinds: frozenset
    around_recording: frozenset
    modality_terms: frozenset
    generic_imaging_terms: frozenset
    around_file_format: frozenset


def _words(values: Optional[Sequence[str]]) -> frozenset:
    return frozenset(str(v).strip().lower() for v in values or () if str(v).strip())


@lru_cache(maxsize=1)
def terms() -> RecordingTerms:
    """The lists of recording_terms.yaml."""
    try:
        data = yaml.safe_load(_PATH.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        log.warning("recording terms not read from %s (%s): no term counts as a modality", _PATH, exc)
        data = {}
    return RecordingTerms(**{name: _words(data.get(name)) for name in RecordingTerms.__dataclass_fields__})
