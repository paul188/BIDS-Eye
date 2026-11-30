"""translation_cache: questions seen before and the SQL they were translated
into, kept so the same question gets the same answer every time
(services/stores/saved_sql.py).

The translation comes from language models and is not repeatable: the same
question gave different SQL, and different results, for 19 of 69 requests in
two runs of the same code. The first translation of a question that found
something is stored and reused from then on, for as long as the translating
code stays the same (pipeline_version). The SQL is stored, not the result, so
new datasets still show up.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy import func
from sqlalchemy.orm import Mapped, mapped_column

from db.base import Base


class CachedTranslationVerdict(str, Enum):
    """What an offline check found for a cached translation; the value is what
    translation_cache.review_verdict holds. NULL there means not checked.

    A str Enum, because the column gives back the plain string: "wrong" ==
    CachedTranslationVerdict.WRONG holds."""
    OK = "ok"
    WRONG = "wrong"  # never served again: the question is translated anew


class CachedTranslation(Base):
    """A question seen before and the SQL it was translated into, reused for
    every later asking of the same question."""

    __tablename__ = "translation_cache"

    # sha256 of pipeline version + normalized question
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    pipeline_version: Mapped[str] = mapped_column(String(16), index=True)
    question: Mapped[str] = mapped_column(Text)
    question_normalized: Mapped[str] = mapped_column(Text, index=True)
    # JSON: sql, params, scored_filters, apply_relevance, rank_query,
    # explanation, filter_sql, relaxed_sql, relaxed
    payload: Mapped[str] = mapped_column(Text)
    total_at_creation: Mapped[int] = mapped_column(Integer)
    hits: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Filled by a later offline check of the translation against the database:
    # a CachedTranslationVerdict value, or NULL (not checked).
    review_verdict: Mapped[str | None] = mapped_column(String(16), nullable=True)
    review_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
