"""query_log: every search request, answered or failed (services/stores/query_log.py)."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text, false
from sqlalchemy import func
from sqlalchemy.orm import Mapped, mapped_column

from db.base import Base


class QueryLog(Base):
    """Every search request: the question, its translation and what it found,
    or the error it ended with.

    Permanent, unlike services/stores/open_searches.py (in memory, 30 minutes) and
    unlike the translation cache (translation_cache.py), which keeps one
    translation per question and none that found nothing.

    Written by the request middleware once the answer is sent
    (observability/request_log.py after_response). request_id is the ID on
    the request's log lines, so a row leads to them and back.

    Anonymous: no column links a row to who asked, and search_history rows
    do not point here. The site's privacy notice promises this
    (frontend/src/components/CookieBanner.vue), so this table needs no storage
    period and stays when a user deletes their history.
    """

    __tablename__ = "query_log"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    # When the request came in (rows before migration 0014: when it was logged).
    asked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    question: Mapped[str] = mapped_column(Text)
    pipeline_version: Mapped[str] = mapped_column(String(16), index=True)
    # JSON, as in translation_cache.payload; NULL, like total, when the search
    # failed (error says how). The four flags below say nothing then.
    payload: Mapped[str | None] = mapped_column(Text, nullable=True)
    total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    from_cache: Mapped[bool] = mapped_column(default=False)
    relaxed: Mapped[bool] = mapped_column(default=False)
    self_corrected: Mapped[bool] = mapped_column(default=False)
    fallback: Mapped[bool] = mapped_column(default=False)
    # Since migration 0014; NULL in older rows (shared: false).
    # Answered by another request's search for the same question, running
    # at the same time (search_pipeline/retrieve/search.py ask).
    shared: Mapped[bool] = mapped_column(default=False, server_default=false())
    # The class of the exception the search raised, never its message.
    error: Mapped[str | None] = mapped_column(String(64), nullable=True)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # The HTTP status sent: 200, 503 when no search slot was free, 500 for a bug.
    status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
