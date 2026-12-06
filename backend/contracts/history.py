"""A user's saved searches, as the search history store returns them."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from contracts.results import QueryResponse


class HistoryEntrySummary(BaseModel):
    id: str
    asked_at: datetime
    question: str
    total: int


class HistoryEntry(BaseModel):
    id: str
    asked_at: datetime
    question: str
    # The answer as it was given then, with a new query_id when its later
    # pages can be served again (services/stores/search_history.py get_entry).
    answer: QueryResponse
