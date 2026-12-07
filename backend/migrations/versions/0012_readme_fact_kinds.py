"""Allow stimulus and design facts read from READMEs.

Revision: 0012
After:    0011

bids_dataset_facts.kind may also be 'stimulus' or 'design'
(services/indexing/readme_profile.py, FactKind). Only widens a CHECK
constraint, so the old backend keeps running while it is applied. The table
is empty on production until the README profiles are imported.
"""

from __future__ import annotations

from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None

_TABLE = "bids_dataset_facts"
_CHECK = "bids_dataset_facts_kind_check"


def _kinds(*kinds: str) -> str:
    return "kind IN (" + ", ".join(f"'{kind}'" for kind in kinds) + ")"


def upgrade() -> None:
    op.drop_constraint(_CHECK, _TABLE, type_="check")
    op.create_check_constraint(_CHECK, _TABLE, _kinds("condition", "paradigm", "stimulus", "design"))


def downgrade() -> None:
    op.execute(f"DELETE FROM {_TABLE} WHERE kind IN ('stimulus', 'design')")
    op.drop_constraint(_CHECK, _TABLE, type_="check")
    op.create_check_constraint(_CHECK, _TABLE, _kinds("condition", "paradigm"))
