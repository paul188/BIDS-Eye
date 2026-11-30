"""Keep the query of a saved search, so its later pages can be served again.

Revision: 0005
After:    0004

search_history.query_state holds services/stores/translated_queries.py
SavedQuery as JSON. Rows saved before have none; their later pages stay
unavailable, as before. Only adds a column: the old backend can keep running
while it is applied.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("search_history", sa.Column("query_state", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("search_history", "query_state")
