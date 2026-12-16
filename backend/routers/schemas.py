"""
routers/schemas.py
----------
Pydantic request and response models for the BIDS-Eye API.

The models the services build are in contracts/; they are imported here
too, so `from routers.schemas import X` still works.
"""

from __future__ import annotations

from datetime import date
from typing import List, Optional

from pydantic import BaseModel, StringConstraints
from typing_extensions import Annotated

from contracts.history import HistoryEntry, HistoryEntrySummary
from contracts.resolve import ScoredFilter
from contracts.results import (
    ChipKind,
    DatasetSchema,
    LinkedPaperSchema,
    ParticipantSummarySchema,
    QueryFilterSchema,
    QueryResponse,
)
from contracts.translation import TextToSQLResult

__all__ = [
    "Catalogue", "ChipKind", "DatasetSchema", "HistoryEnabled", "HistoryEntry", "HistoryEntrySummary",
    "HistoryList", "LinkedPaperSchema", "ParticipantSummarySchema", "QueryFilterSchema",
    "QueryRequest", "QueryResponse", "ScoredFilter", "SearchReply", "TextToSQLResult",
]


class QueryRequest(BaseModel):
    # The frontend sends nothing blank and at most 2000 characters; the same
    # rules here, so no search (and no daily search) is spent on whitespace.
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class SearchReply(BaseModel):
    """POST /query: the search's answer, the same for everyone who asked, and
    where it was saved for this user."""
    answer: QueryResponse
    # The search_history row the answer was saved as; None for a user who
    # has not turned the history on (services/stores/search_history.py).
    history_id: Optional[str] = None


class Catalogue(BaseModel):
    """GET /catalogue: what the search covers (services/catalogue_summary.py)."""
    datasets: int
    last_updated: Optional[date] = None


class HistoryList(BaseModel):
    """A user's saved searches, newest first; none while ``enabled`` is false."""
    enabled: bool
    retention_days: int
    entries: List[HistoryEntrySummary] = []


class HistoryEnabled(BaseModel):
    enabled: bool
