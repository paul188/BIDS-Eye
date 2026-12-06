"""BIDS filename entities a user may type as a scan term ("dir-AP", "acq-highres").

Such a term names a file property, not a word a README uses: "resting-state
fMRI with dir-AP and dir-PA scans" was searched as the text 'dir-ap' and
'dir-pa' and found 1 of 58 datasets (gold request qf23). The crawler
(BIDS-SQL/input_pipeline.py) stores each file's entities in
bids_objects.other_entities under pybids' long names; entity_condition()
turns the term into a condition on that.
"""
from __future__ import annotations

import re
from typing import Optional

from sqlglot import exp

from services.sources import rows  # backend/ is on the path wherever the vocabulary runs
from services.sources.expressions import json_text

# The file row of the filter lines' EXISTS (CatalogueField .stored.alias).
_FILE_ROW = "o2"

# BIDS key in the filename -> pybids name in other_entities. Only names that
# occur in the catalogue (checked on the live database, 2026-11-27).
# sub, ses, task and run have columns of their own and are not listed.
ENTITY_NAMES = {
    "acq": "acquisition",
    "trc": "tracer",
    "stain": "staining",
    "rec": "reconstruction",
    "dir": "direction",
    "echo": "echo",
    "flip": "flip",
    "inv": "inv",
    "mt": "mt",
    "part": "part",
    "recording": "recording",
    "space": "space",
    "atlas": "atlas",
    "hemi": "hemisphere",
    "res": "resolution",
    "label": "label",
    "desc": "desc",
    "sample": "sample",
    "tracksys": "tracksys",
}

# Not ce (contrast agent): "CE-MRI" is the usual name of contrast-enhanced MRI.

# The labels an entity can have where the specification fixes them; a term
# like "echo-planar" or "part-time" is a word, not an entity.
_LABELS = {
    "echo": r"[0-9]+", "flip": r"[0-9]+", "inv": r"[0-9]+",
    "mt": r"on|off", "part": r"mag|phase|real|imag", "hemi": r"L|R",
}

# The whole term is one key-label pair, as in a filename: labels are
# alphanumeric (BIDS specification, "Entities").
_ENTITY_RE = re.compile(r"_?(?P<key>[a-z]+)-(?P<label>[A-Za-z0-9]+)", re.IGNORECASE)


def entity_condition(term: str, objects_table: str = "bids_objects") -> Optional[exp.Exists]:
    """An EXISTS on the files that carry the entity *term* names, or None.

    The label is compared without case: users write "dir-ap" for files named
    dir-AP.
    """
    match = _ENTITY_RE.fullmatch(term.strip())
    if not match:
        return None
    key = match.group("key").lower()
    name = ENTITY_NAMES.get(key)
    if name is None:
        return None
    if key in _LABELS and not re.fullmatch(_LABELS[key], match.group("label"), re.IGNORECASE):
        return None
    label = match.group("label").lower()
    value = exp.Lower(this=json_text(exp.column("other_entities", table=_FILE_ROW), name))
    return rows.has_row(objects_table, value.eq(exp.Literal.string(label)), row=_FILE_ROW, alias="d")


# File types a term can end in to name files ("_desc-preproc_bold.nii.gz").
_EXTENSIONS = (".nii.gz", ".nii", ".tsv.gz", ".tsv", ".json", ".edf", ".bdf", ".set", ".fdt",
               ".fif", ".vhdr", ".vmrk", ".eeg", ".gii", ".bval", ".bvec", ".snirf", ".mat")
_FILE_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")


def file_ending_condition(term: str, objects_table: str = "bids_objects") -> Optional[exp.Exists]:
    """An EXISTS on the files whose name ends in *term*, or None.

    "datasets containing files that end in _desc-preproc_bold.nii.gz" was
    searched as the text 'desc-preproc-bold-nii-gz' and found none of the 3
    datasets that have such files (gold request qx11, 2026-12-02); their paths
    end in it. A bare extension (".nii.gz") is a file format, not a name, and
    is left to the extension column. Compared without case.
    """
    ending = term.strip()
    lower = ending.lower()
    if not _FILE_NAME_RE.fullmatch(ending):
        return None
    extension = next((e for e in _EXTENSIONS if lower.endswith(e)), None)
    if extension is None or len(lower) == len(extension):
        return None
    ending_of_path = exp.Lower(this=exp.Right(this=exp.column("path", table=_FILE_ROW),
                                              expression=exp.Literal.number(len(lower))))
    return rows.has_row(objects_table, ending_of_path.eq(exp.Literal.string(lower)), row=_FILE_ROW, alias="d")
