"""The sidecar values of each dataset, without the 2.7 million file rows.

Revision: 0010
After:    0009

bids_sidecar_values has one row per distinct (dataset, datatype, suffix,
task, sidecar key, value) of the files, for the keys the search compares
(services/schema/sidecar_values.py fills it after each crawl). A condition on
one sidecar key, such as "an EEG recording longer than an hour", then reads
the few rows of that key instead of parsing the JSON of every file
(sql_rewriter._use_precomputed): 13 to 32 seconds on production on 2026-12-02
for the keys without an expression index.

Only adds a table, so the old backend can keep running while it is applied.
The new backend reads the table only for the keys it holds rows of
(database_stats.ValueCounts), so an empty table changes nothing until it is
filled: `python post_crawl.py --all --only sidecar_values`.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "bids_sidecar_values",
        sa.Column("dataset_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("bids_datasets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("datatype", sa.Text()),
        sa.Column("suffix", sa.Text()),
        sa.Column("task", sa.Text()),
        # The sidecar key as the files write it, e.g. 'RecordingDuration'.
        sa.Column("key", sa.Text(), nullable=False),
        # other_entities ->> key: what a condition on the file row compares.
        sa.Column("value", sa.Text(), nullable=False),
    )
    op.create_index("ix_bids_sidecar_values_key_dataset", "bids_sidecar_values", ["key", "dataset_id"])
    op.create_index("ix_bids_sidecar_values_dataset", "bids_sidecar_values", ["dataset_id"])


def downgrade() -> None:
    op.drop_table("bids_sidecar_values")
