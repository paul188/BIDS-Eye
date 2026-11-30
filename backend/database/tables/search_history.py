"""The searches of users who turned on "Remember my searches and search results"
(services/stores/search_history.py).

The only tables that hold something about a user, and only for users who
asked for it. query_log (query_log.py) stays anonymous: nothing here points
at it.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import BigInteger, DateTime, ForeignKey, Integer, Text
from sqlalchemy import func
from sqlalchemy.orm import Mapped, mapped_column

from db.base import Base


class SearchHistoryConsent(Base):
    """A user who turned on "Remember my searches and search results".

    The row is the consent (GDPR Art. 6(1)(a)): searches are kept in
    search_history only while it exists, and deleting it deletes them. The
    user is GitHub's account number, not the login: a login can be renamed,
    and a released one can be taken by someone else.
    """

    __tablename__ = "search_history_consents"

    github_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    consented_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # Last search saved or history read; the consent ends RETENTION_DAYS after it.
    last_used_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )


class SearchHistoryEntry(Base):
    """One search of a user with a SearchHistoryConsent row, as it was answered."""

    __tablename__ = "search_history"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    github_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("search_history_consents.github_id", ondelete="CASCADE"),
        index=True,
    )
    asked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    question: Mapped[str] = mapped_column(Text)
    total: Mapped[int] = mapped_column(Integer)
    # JSON of the QueryResponse the user got: translation, chips, first page.
    answer: Mapped[str] = mapped_column(Text)
    # JSON of the query its later pages are served from
    # (services/stores/open_searches.py SavedQuery); NULL when there was none.
    query_state: Mapped[str | None] = mapped_column(Text, nullable=True)
