"""Search vectors without accents, as the question side folds them.

Revision: 0006
After:    0005

A question is folded by backend/vocabulary/text_search/text_fold.py: "Sjögren" is
searched as "sjogren". The vectors kept the accent ('sjögren'), so the word
never matched. Query and document words must be normalised the same way
(Manning, Raghavan & Schütze, Introduction to Information Retrieval, §2.2.1).

Two text search configurations take the place of 'english' and 'simple':
the same parser, stemmer and stop words, with unaccent first (as in the
PostgreSQL manual's unaccent example). unaccent also spells out ß, ø, æ and
ligatures. The four vectors are regenerated with them; each keeps its
expression otherwise, read from the database here. The two GIN indexes on
to_tsvector('english', name / description_text) go: no query uses them.

Rewrites every row of bids_datasets (seconds for ~1,600 datasets). Deploy
the backend of this revision with it (it queries 'bidseye_english'), then
rebuild bids_word_forms
(ingest/openneuro-crawler/post_crawl.py --all --only word_forms): it is counted
from search_tsv_exact.
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

VECTORS = ("search_tsv", "search_tsv_papers", "search_tsv_exact", "search_tsv_exact_papers")
CONFIGS = {"english": "bidseye_english", "simple": "bidseye_simple"}
_UNUSED_INDEXES = {
    "idx_bids_datasets_name_fts":
        "(to_tsvector('english'::regconfig, (COALESCE(name, ''::character varying))::text))",
    "idx_bids_datasets_description_text_fts":
        "(to_tsvector('english'::regconfig, COALESCE(description_text, ''::text)))",
}


def _regenerate(renames: dict[str, str]) -> None:
    """Regenerate each vector with its configurations renamed, keeping its indexes."""
    bind = op.get_bind()
    for column in VECTORS:
        expression = bind.execute(text(
            "SELECT generation_expression FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'bids_datasets' "
            "AND column_name = :column"), {"column": column}).scalar_one()
        for old, new in renames.items():
            expression = expression.replace(f"'{old}'::regconfig", f"'{new}'::regconfig")
        indexes = bind.execute(text(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
            "AND tablename = 'bids_datasets' AND indexdef LIKE :uses"),
            {"uses": f"%({column})"}).scalars().all()
        op.execute(f"ALTER TABLE bids_datasets DROP COLUMN {column}")
        op.execute(f"ALTER TABLE bids_datasets ADD COLUMN {column} tsvector "
                   f"GENERATED ALWAYS AS ({expression}) STORED")
        for index in indexes:
            op.execute(index)


# Also run by the tests' scratch schemas (tests/postgres.py fresh_schema).
# The configurations go into the current schema; hword, hword_part and word
# are the token types that can hold letters outside a-z.
CONFIG_SQL = ["CREATE EXTENSION IF NOT EXISTS unaccent WITH SCHEMA public"]
for _base, _dictionary in (("english", "english_stem"), ("simple", "simple")):
    CONFIG_SQL += [
        f"CREATE TEXT SEARCH CONFIGURATION {CONFIGS[_base]} (COPY = pg_catalog.{_base})",
        f"ALTER TEXT SEARCH CONFIGURATION {CONFIGS[_base]} ALTER MAPPING FOR hword, hword_part, word "
        f"WITH public.unaccent, pg_catalog.{_dictionary}"]


def upgrade() -> None:
    for statement in CONFIG_SQL:
        op.execute(statement)
    _regenerate(CONFIGS)
    for index in _UNUSED_INDEXES:
        op.execute(f"DROP INDEX IF EXISTS {index}")


def downgrade() -> None:
    for index, expression in _UNUSED_INDEXES.items():
        op.execute(f"CREATE INDEX IF NOT EXISTS {index} ON bids_datasets USING gin {expression}")
    _regenerate({new: old for old, new in CONFIGS.items()})
    for config in CONFIGS.values():
        op.execute(f"DROP TEXT SEARCH CONFIGURATION {config}")
