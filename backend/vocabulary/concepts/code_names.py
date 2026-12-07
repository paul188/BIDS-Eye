"""
code_names.py
-------------
The name a stored code is shown under ("fmri_bold" → "fMRI",
"parkinsons_disease" → "Parkinson's disease"), for chips, summaries and
anything else a person reads.

The names are the entries' short_label, else their label, in
value_mappings.yaml; no module keeps its own table of names. Labels are
written as they read inside a sentence (tools/label_case.py), so a
caller that starts a line with one capitalises it itself.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Dict, FrozenSet, Iterable, Optional

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _names() -> Dict[str, Dict[str, str]]:
    """{field: {standard_code: name}}; empty when the vocabulary cannot be
    loaded, cached so the import is not tried again on every call."""
    import yaml
    try:
        from vocabulary.concepts.yaml_to_llamaindex import code_name_db
    except (ImportError, OSError, yaml.YAMLError) as exc:
        log.warning("curated vocabulary not available (%s); codes are shown as written", exc)
        return {}
    return code_name_db


def code_name(field: str, code: str) -> str:
    """The name of *code* in *field*; the code with spaces for underscores
    when the vocabulary has no entry for it."""
    code = str(code or "").strip()
    return _names().get(field, {}).get(code) or code.replace("_", " ")


@lru_cache(maxsize=1)
def _group_names() -> Dict[str, Dict[FrozenSet[str], str]]:
    """{field: {codes of a group: its name}}; empty without the vocabulary."""
    import yaml
    try:
        from vocabulary.concepts.yaml_to_llamaindex import group_name_db
    except (ImportError, OSError, yaml.YAMLError) as exc:
        log.warning("curated vocabulary not available (%s); groups are shown by their codes", exc)
        return {}
    return group_name_db


def group_name(field: str, codes: Iterable[str]) -> Optional[str]:
    """The name of the group whose codes are exactly *codes* ("patients"
    asks for 117 diagnoses: "any diagnosis"); None when no group has them."""
    return _group_names().get(field, {}).get(frozenset(codes))


@lru_cache(maxsize=1)
def _sidecar_entries() -> Dict[str, str]:
    """{sidecar key, lower case: standard_code} of the sidecar_fields entries
    (their codes and synonyms: both scanner model spellings are one entry)."""
    import yaml
    try:
        from vocabulary.concepts.yaml_to_llamaindex import leaf_db
    except (ImportError, OSError, yaml.YAMLError) as exc:
        log.warning("curated vocabulary not available (%s); sidecar keys are shown as written", exc)
        return {}
    return leaf_db.get("sidecar_fields", {})


def sidecar_key_name(key: str) -> str:
    """The name of a sidecar *key* ("ManufacturersModelName" → "scanner
    model"); the key split into words when the vocabulary has no entry for it
    ("SliceThickness" → "slice thickness"), an abbreviation kept in capitals
    ("EEGChannelCount" → "EEG channel count")."""
    code = _sidecar_entries().get(str(key or "").strip().lower())
    if code:
        return code_name("sidecar_fields", code)
    words = re.findall(r"[A-Z0-9]+(?![a-z])|[A-Z]?[a-z]+", str(key or "").strip())
    return " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in words)
