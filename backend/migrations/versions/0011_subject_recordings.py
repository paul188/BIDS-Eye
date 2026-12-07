"""What each participant was recorded with, and for how long.

Revision: 0011
After:    0010

bids_subject_recordings has one row per dataset, subject, session and kind
of recording (datatype, suffix, task): how many recordings of that kind the
session has, and their total length in seconds where every one of them gives
its RecordingDuration (EEG, MEG, iEEG, fNIRS). Step 2 of
docs/plans/Recording inventory plan.md: "EEG with 10 hours per participant"
reads these rows instead of adding up the files' sidecars.
services/schema/subject_recordings.py fills it after each crawl.

Only adds a table, so the old backend can keep running while it is applied.
Empty until filled: `python post_crawl.py --all --only recordings`.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "bids_subject_recordings",
        sa.Column("dataset_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("bids_datasets.id", ondelete="CASCADE"), nullable=False),
        # bids_objects.subject: the label without 'sub-'.
        sa.Column("subject", sa.Text(), nullable=False),
        # NULL when the dataset has no sessions.
        sa.Column("session", sa.Text()),
        sa.Column("datatype", sa.Text()),
        sa.Column("suffix", sa.Text()),
        sa.Column("task", sa.Text()),
        # Recordings of this kind in the session.
        sa.Column("runs", sa.Integer(), nullable=False),
        # Their total length; NULL when one of them gives none.
        sa.Column("seconds", sa.Double()),
    )
    op.create_index("ix_bids_subject_recordings_dataset", "bids_subject_recordings", ["dataset_id"])
    op.create_index("ix_bids_subject_recordings_kind", "bids_subject_recordings",
                    ["datatype", "suffix", "dataset_id"])


def downgrade() -> None:
    op.drop_table("bids_subject_recordings")
