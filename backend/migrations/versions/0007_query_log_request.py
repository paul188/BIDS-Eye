"""query_log: the request behind each row, and rows for failed searches.

Revision: 0007
After:    0006

The request middleware now writes the row once the answer is sent
(services/stores/query_log.py), so it can say which request it was and how
it ended: request_id (the ID on the request's log lines), status and
duration_ms; error names the exception class of a failed search; shared marks
a request answered by another request's search. A failed search has no
payload and no total, so both may be NULL now.

Only adds columns and drops two NOT NULLs: the old backend keeps writing its
rows while this is applied (shared gets its server default).
"""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.add_column("query_log", sa.Column("shared", sa.Boolean(), server_default=sa.false(),
                                         nullable=False))
    op.add_column("query_log", sa.Column("error", sa.String(length=64), nullable=True))
    op.add_column("query_log", sa.Column("request_id", sa.String(length=64), nullable=True))
    op.add_column("query_log", sa.Column("status", sa.Integer(), nullable=True))
    op.add_column("query_log", sa.Column("duration_ms", sa.Integer(), nullable=True))
    op.create_index("ix_query_log_request_id", "query_log", ["request_id"])
    op.alter_column("query_log", "payload", existing_type=sa.Text(), nullable=True)
    op.alter_column("query_log", "total", existing_type=sa.Integer(), nullable=True)


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    # Rows of failed searches have no payload; they cannot go back under NOT NULL.
    op.execute("DELETE FROM query_log WHERE payload IS NULL OR total IS NULL")
    op.alter_column("query_log", "total", existing_type=sa.Integer(), nullable=False)
    op.alter_column("query_log", "payload", existing_type=sa.Text(), nullable=False)
    op.drop_index("ix_query_log_request_id", table_name="query_log")
    for column in ("duration_ms", "status", "request_id", "error", "shared"):
        op.drop_column("query_log", column)
