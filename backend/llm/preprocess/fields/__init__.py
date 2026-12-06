"""The search fields whose terms become filter lines of their own (base.py)."""
from __future__ import annotations

from typing import FrozenSet, Tuple

from services.schema.fields import CatalogueField

from .base import SearchField
from .diagnoses import Diagnoses
from .institutions import Institutions
from .locations import Locations
from .scans import Scans, ScanLines

DIAGNOSES = Diagnoses()
# Not a SearchField: its lines are written by Scans.lines() (scans.py).
SCANS = Scans()

# Their lines are written together, in this order. The diagnoses are written
# in two places: asked ones first in the block, excluded ones after these.
SEARCH_FIELDS: Tuple[SearchField, ...] = (Institutions(), Locations())

ALL_FIELDS: Tuple[SearchField, ...] = (DIAGNOSES,) + SEARCH_FIELDS

# Resolved by the retriever but written only by their field: the generic
# code lines and the VOCABULARY MISS block leave them out. Not diagnosis:
# the block searches its unresolved asked terms (Diagnoses.unresolved_left).
OWN_LINE_RAG_FIELDS: FrozenSet[CatalogueField] = frozenset(
    f.rag_field for f in SEARCH_FIELDS if f.rag_field is not None)

__all__ = ["ALL_FIELDS", "DIAGNOSES", "SCANS", "SEARCH_FIELDS", "OWN_LINE_RAG_FIELDS", "ScanLines", "SearchField"]
