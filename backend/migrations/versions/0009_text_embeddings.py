"""Store embeddings of dataset texts, to find datasets by meaning.

Revision: 0009
After:    0008

bids_text_embeddings holds one vector per dataset, embedded text and model
(services/indexing/text_embeddings.py fills it; which texts:
backend/vocabulary/text_search/text_sources.py, EMBEDDED_TEXT). text_sha is the hash of
model and text, so a rerun embeds only what changed. The vectors are plain
REAL[]: the catalogue is small enough to compare them in memory, so the
database needs no pgvector.

Nothing reads the table yet. Only adds a table, so the old backend can keep
running while it is applied. (services/schema/tables.py declares it since
2026-12-02, so check_schema also checks it at startup.)
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "bids_text_embeddings",
        sa.Column("dataset_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("bids_datasets.id", ondelete="CASCADE"), primary_key=True),
        # The bids_datasets column the text comes from, e.g. 'llm_profile'.
        sa.Column("source", sa.Text(), primary_key=True),
        # The embedding model, e.g. 'BAAI/bge-small-en-v1.5'.
        sa.Column("model", sa.Text(), primary_key=True),
        sa.Column("text_sha", sa.Text(), nullable=False),
        # Unit length, so a dot product is the cosine similarity.
        sa.Column("vector", postgresql.ARRAY(sa.REAL()), nullable=False),
        sa.Column("embedded_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("bids_text_embeddings")
