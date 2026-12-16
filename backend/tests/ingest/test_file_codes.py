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
    ("task", "rest001", "resting_state"),                       # ds008798
    ("task", "restingopen", "resting_state_eyes_open"),         # ds008349
    ("task", "restingclose", "resting_state_eyes_closed"),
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
    assert fc.rewrites_of(section) == {
        "x": "first", "shared": "first", "y": "inner", "own": "own", "z": "own"}


def test_dataset_codes_are_not_applied() -> None:
    section = {"a": {"standard_code": "a", "codes": [],
                     "dataset_codes": [{"raw": "b", "datasets": ["ds000001"]}]}}
    assert fc.rewrites_of(section) == {}


def test_every_column_has_a_vocabulary_section() -> None:
    for column in fc.COLUMNS:
        assert fc.rewrites(column.section), column


# BIDS suffixes deliberately left as typed. A suffix in `codes:` is also an
# exact search term, so these would capture other meanings.
_LEFT_AS_TYPED = {
    "PD": "the shorthand is Parkinson's disease (see proton_density_mri)",
    "trace": "an ordinary word: 'trace conditioning', 'eye trace'",
    "markers": "an ordinary word: 'biomarkers', 'event markers'",
    **dict.fromkeys(
        ("2PE", "BF", "CARS", "CONF", "DF", "DIC", "FLUO", "MPE", "NLO", "OCT",
         "PC", "PLI", "SEM", "SPIM", "SR", "TEM", "XPCT", "uCT"),
        "microscopy abbreviation (PC, SEM, SR, ...); no microscopy on OpenNeuro"),
}
# Sidecar tables and masks: bookkeeping, not recordings.
_BOOKKEEPING = {"channels", "coordsystem", "electrodes", "defacemask"}
_CATCH_ALL = "entities_and_processing_keys"


def _bids_suffixes() -> list:
    path = ROOT / "backend" / "tests" / "data" / "bids_raw_suffixes.tsv"
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    return sorted({line.split("\t")[1] for line in lines[1:]})


@pytest.mark.parametrize("suffix", _bids_suffixes())
def test_every_bids_suffix_has_a_decision(suffix: str) -> None:
    code = fc.rewrites("suffix").get(suffix.lower())
    if suffix in _LEFT_AS_TYPED:
        assert code is None, f"{suffix} is listed now; drop it from _LEFT_AS_TYPED"
        return
    assert code, f"BIDS suffix {suffix} has no entry in value_mappings.yaml"
    assert code != _CATCH_ALL or suffix in _BOOKKEEPING, f"{suffix} is a recording, not bookkeeping"


@pytest.mark.parametrize("typed, code", [
    ("inplanet1", "in_plane_t1"),
    ("mtr", "magnetization_transfer_ratio"),
    ("mtsat", "magnetization_transfer_saturation"),
    ("r1map", "t1_map"),
    ("mp2rage", "mp2rage"),
])
def test_suffixes_found_raw_on_openneuro(typed: str, code: str) -> None:
    assert fc.rewrites("suffix")[typed] == code
