"""A local copy of the Research Organization Registry, to match site names.

Revision: 0015
After:    0014

bids_site_places was filled by ROR's online affiliation matching. That
matching depends on how a name is typed: 'University of Tübingen' matched,
'University of Tuebingen' did not; 'McGill University' matched, the scanner
header's 'Mc Gill University' did not, and 'Mc Connell Brain Imaging Centre'
went to a centre in Vancouver. bids_ror_names holds every name of every
active ROR organisation under the key institution_index.normalize() gives it,
so a site name is compared after the same normalisation a question gets
(Manning, Raghavan & Schütze, Introduction to Information Retrieval, §2.2.3).

Only adds an empty table: the old backend keeps running. Fill it with
ingest/openneuro-crawler/remote/ror_registry.py, then match the site names
again (post_crawl.py --all --only places).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "bids_ror_names",
        sa.Column("key", sa.Text()),
        sa.Column("ror_id", sa.Text()),
        sa.Column("kind", sa.Text()),
        sa.Column("institution", sa.Text()),
        sa.Column("city", sa.Text()),
        sa.Column("region", sa.Text()),
        sa.Column("country", sa.Text()),
        sa.Column("country_code", sa.Text()),
        sa.Column("lat", sa.Double()),
        sa.Column("lng", sa.Double()),
        sa.Column("release", sa.Text()),
    )
    op.create_index("ix_bids_ror_names_key", "bids_ror_names", ["key"])
    op.create_index("ix_bids_ror_names_ror_id", "bids_ror_names", ["ror_id"])


def downgrade() -> None:
    op.drop_table("bids_ror_names")
