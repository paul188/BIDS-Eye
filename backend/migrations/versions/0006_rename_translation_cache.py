"""Rename query_interpretations to translation_cache.

Revision: 0006
After:    0005

The table is a cache: questions seen before and the SQL they were translated
into (database/tables/translation_cache.py). The new name says so. Its rows,
primary key and three indexes are kept and renamed; nothing is copied.

A backend older than this revision still reads query_interpretations: from
the moment this runs until the new backend is up, its cache lookups fail,
are logged, and each question is translated anew (saved_sql.get and put
catch the database error). Searches keep working.
"""

from __future__ import annotations

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

_OLD, _NEW = "query_interpretations", "translation_cache"
_INDEXED = ("created_at", "pipeline_version", "question_normalized")


def _rename(old: str, new: str) -> None:
    # Searches never touch this table, but a cache lookup may hold a lock on it.
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.rename_table(old, new)
    op.execute(f"ALTER TABLE {new} RENAME CONSTRAINT {old}_pkey TO {new}_pkey")
    for column in _INDEXED:
        op.execute(f"ALTER INDEX ix_{old}_{column} RENAME TO ix_{new}_{column}")


def upgrade() -> None:
    _rename(_OLD, _NEW)


def downgrade() -> None:
    _rename(_NEW, _OLD)
