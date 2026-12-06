"""The search fields whose terms become filter lines of their own (base.py)."""
from __future__ import annotations

from typing import FrozenSet, Tuple

from ..plan import RAGField
from .base import SearchField
from .institutions import Institutions
from .locations import Locations

# In the order their lines are written.
SEARCH_FIELDS: Tuple[SearchField, ...] = (Institutions(), Locations())

# Resolved by the retriever but written only by their field: the generic
# code lines and the VOCABULARY MISS block leave them out.
OWN_LINE_RAG_FIELDS: FrozenSet[RAGField] = frozenset(
    f.rag_field for f in SEARCH_FIELDS if f.rag_field is not None)

__all__ = ["SEARCH_FIELDS", "OWN_LINE_RAG_FIELDS", "SearchField"]
