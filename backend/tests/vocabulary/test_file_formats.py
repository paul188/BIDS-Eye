"""The file_format section of value_mappings.yaml (file_formats.py).

Live 2026-12-06: "datasets that have files with a .bvec ending" searched the
word "bvec" in dataset text (10 datasets); 169 datasets have .bvec files.
"""
from __future__ import annotations

from collections import Counter

import pytest
import yaml

from vocabulary.concepts.file_formats import all_extensions, file_formats, format_of_extension, formats_named, members
from vocabulary.vocabulary_lists import LISTS_DIR


def _datatype_codes() -> set:
    data = yaml.safe_load((LISTS_DIR / "value_mappings.yaml").read_text(encoding="utf-8"))
    return {v["standard_code"] for v in data["datatype"].values()
            if isinstance(v, dict) and v.get("standard_code")}


def test_every_format_names_lower_case_extensions_with_a_dot() -> None:
    for entry in file_formats().values():
        if entry.is_group:
            assert not entry.extensions, entry.key
            continue
        assert entry.extensions, entry.key
        for extension in entry.extensions:
            assert extension.startswith(".") and extension == extension.lower(), (entry.key, extension)


def test_an_extension_belongs_to_one_format() -> None:
    counts = Counter(e for entry in file_formats().values() for e in entry.extensions)
    assert [e for e, n in counts.items() if n > 1] == []


def test_datatypes_and_groups_exist() -> None:
    formats = file_formats()
    datatypes = _datatype_codes()
    for entry in formats.values():
        assert set(entry.datatypes) <= datatypes, (entry.key, set(entry.datatypes) - datatypes)
        for group in entry.broader:
            assert group in formats and formats[group].is_group, (entry.key, group)


def test_a_name_belongs_to_one_format() -> None:
    names = Counter(n.strip().lower() for entry in file_formats().values() for n in set(entry.names))
    assert [n for n, k in names.items() if k > 1] == []


@pytest.mark.parametrize("extension, key", [
    (".bvec", "diffusion_b_vectors"),
    ("bvec", "diffusion_b_vectors"),
    (".EDF", "european_data_format"),
    (".set", "eeglab_format"),
    (".fdt", "eeglab_format"),
    (".vhdr", "brainvision_format"),
    (".fif", "neuromag_fif"),
    (".meg4", "ctf_meg_format"),
    (".snirf", "snirf_format"),
    (".nii.gz", "nifti_compressed"),
    (".dtseries.nii", "cifti"),
    (".surf.gii", "gifti"),
])
def test_format_of_extension(extension: str, key: str) -> None:
    found = format_of_extension(extension)
    assert found is not None and found.key == key


def test_the_formats_are_linked_to_their_datatype() -> None:
    assert format_of_extension(".bvec").datatypes == ("diffusion_mri",)
    assert set(format_of_extension(".edf").datatypes) == {"electroencephalography", "intracranial_eeg"}
    # A container format belongs to no datatype.
    assert format_of_extension(".nii.gz").datatypes == ()


def test_groups_hold_their_formats() -> None:
    assert {f.key for f in members("diffusion_gradient_files")} == {"diffusion_b_vectors", "diffusion_b_values"}
    assert {f.key for f in members("nifti")} == {"nifti_compressed", "nifti_uncompressed"}
    meg = {f.key for f in members("meg_formats")}
    assert meg == {"neuromag_fif", "ctf_meg_format", "kit_yokogawa_format"}
    assert meg < {f.key for f in members("electrophysiology_formats")}


def test_all_extensions_longest_first() -> None:
    extensions = all_extensions()
    assert extensions.index(".nii.gz") < extensions.index(".nii")
    assert extensions.index(".dtseries.nii") < extensions.index(".nii")


def test_a_ctf_folder_is_no_brainvision_recording() -> None:
    # Every CTF MEG .ds folder holds a .eeg file (all 9 datasets with .eeg and
    # no .vhdr, 2026-12-06): BrainVision is found by its header and markers.
    assert format_of_extension(".eeg") is None
    assert format_of_extension(".vhdr").key == "brainvision_format"


@pytest.mark.parametrize("term, keys", [
    (".bvec", {"diffusion_b_vectors"}),
    ("bvec", {"diffusion_b_vectors"}),
    ("files with a .bvec ending", {"diffusion_b_vectors"}),
    ("EDF files", {"european_data_format"}),
    ("EEGLAB", {"eeglab_format"}),
    (".SET", {"eeglab_format"}),
    ("NIfTI images", {"nifti_compressed", "nifti_uncompressed"}),
    ("bvecs and bvals", {"diffusion_b_vectors", "diffusion_b_values"}),
    ("SNIRF format", {"snirf_format"}),
])
def test_formats_named(term: str, keys: set) -> None:
    assert {f.key for f in formats_named(term)} == keys


@pytest.mark.parametrize("term", ["set", "EEG", "EEG files", "video", "resting state", "MEG data",
                                  "_eeg.edf", "", "files"])
def test_other_terms_name_no_format(term: str) -> None:
    assert formats_named(term) == ()


def test_an_extension_names_its_own_files_only() -> None:
    # ".dtseries.nii" found every CIFTI file type: 12 datasets, not 8 (2026-12-06).
    assert [f.extensions for f in formats_named(".dtseries.nii")] == [(".dtseries.nii",)]
    assert [f.extensions for f in formats_named(".fdt files")] == [(".fdt",)]
    assert [f.extensions for f in formats_named("EEGLAB")] == [(".set", ".fdt")]
    assert formats_named(".edf")[0].only_in_datatypes
