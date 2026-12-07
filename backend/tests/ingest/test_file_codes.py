"""Data types, suffixes, tasks and diagnoses as standard codes (remote/file_codes.py).

Uses the real vocabulary (backend/vocabulary/lists/value_mappings.yaml).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_CRAWLER = ROOT / "ingest" / "openneuro-crawler"
if str(_CRAWLER) not in sys.path:
    sys.path.insert(0, str(_CRAWLER))

from remote import file_codes as fc  # noqa: E402


@pytest.mark.parametrize("section, typed, code", [
    ("datatype", "func", "functional_mri"),
    ("datatype", "anat", "anatomical_mri"),
    ("datatype", "eeg", "electroencephalography"),
    ("datatype", "dwi", "diffusion_mri"),
    ("suffix", "bold", "fmri_bold"),
    ("suffix", "t1w", "t1_weighted_mri"),
    ("task", "rest", "resting_state"),
    ("diagnosis", "hc", "healthy_control"),
])
def test_typed_values_get_their_standard_code(section, typed, code) -> None:
    assert fc.rewrites(section)[typed] == code


def test_entries_at_any_depth_count_and_the_first_listing_wins() -> None:
    section = {
        "group": {
            "label": "a group",
            "first": {"standard_code": "first", "codes": ["X", "shared"]},
            "deeper": {"inner": {"standard_code": "inner", "codes": ["shared", "y"]}},
        },
        "own": {"standard_code": "own", "codes": ["OWN", "z"]},
    }
    assert fc.rewrites_of(section) == {"x": "first", "shared": "first", "y": "inner", "z": "own"}


def test_dataset_codes_are_not_applied() -> None:
    section = {"a": {"standard_code": "a", "codes": [],
                     "dataset_codes": [{"raw": "b", "datasets": ["ds000001"]}]}}
    assert fc.rewrites_of(section) == {}


def test_every_column_has_a_vocabulary_section() -> None:
    for column in fc.COLUMNS:
        assert fc.rewrites(column.section), column
