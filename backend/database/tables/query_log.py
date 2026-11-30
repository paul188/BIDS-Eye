"""query_log: every search that was run (services/stores/query_log.py)."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy import func
from sqlalchemy.orm import Mapped, mapped_column

from db.base import Base


class QueryLog(Base):
    """Every search that was run: the question, its translation and what it found.

    Permanent, unlike services/stores/open_searches.py (in memory, 30 minutes) and
    unlike the translation cache (translation_cache.py), which keeps one
    translation per question and none that found nothing.

    Anonymous: no column links a row to who asked, and search_history rows
    do not point here. The site's privacy notice promises this
    (frontend/src/components/CookieBanner.vue), so this table needs no storage
    period and stays when a user deletes their history.
    """

    __tablename__ = "query_log"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    asked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    question: Mapped[str] = mapped_column(Text)
    pipeline_version: Mapped[str] = mapped_column(String(16), index=True)
    # JSON, as in translation_cache.payload
    payload: Mapped[str] = mapped_column(Text)
    total: Mapped[int] = mapped_column(Integer)
    from_cache: Mapped[bool] = mapped_column(default=False)
    relaxed: Mapped[bool] = mapped_column(default=False)
    self_corrected: Mapped[bool] = mapped_column(default=False)
    fallback: Mapped[bool] = mapped_column(default=False)
