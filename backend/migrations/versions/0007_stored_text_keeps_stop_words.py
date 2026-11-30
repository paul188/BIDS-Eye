"""The stemmed search vectors keep every word, stop words included.

Revision: 0007
After:    0006

PostgreSQL's english configuration drops 127 stop words from a text, among
them "down", "who", "no", "not", "after", "all" and "i". The stored text lost
words that carry meaning in this catalogue: "Down syndrome" was stored as
'syndrom' alone, "WHO grade II glioma" without 'who', "bipolar I" as
'bipolar', "no medication" like "medication". Introduction to Information
Retrieval (Manning, Raghavan & Schütze, §2.2.2) notes that IR systems moved
from large stop lists to small ones to none: the words cost little to keep,
and phrase searches need them.

bidseye_english_all is bidseye_english (0006) with the english snowball
stemmer without its stop word list. search_tsv and search_tsv_papers are
regenerated with it; the exact vectors use 'simple', which never had stop
words.

Queries keep bidseye_english and so still drop the stop words: the results do
not change. Positions are the same as before (the english configuration
counted the dropped words too), so a phrase query matches as it did. A query
can now ask for a stop word once the search writes its queries with
TEXT_CONFIG (services/fulltext/vectors.py); that changes results and needs a
benchmark first.

Rewrites every row of bids_datasets (seconds for ~1,600 datasets); the old
backend keeps working on the new columns.
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

STEMMED = "bidseye_english"
ALL_WORDS = "bidseye_english_all"
_STEMMER = "bidseye_english_stem"
VECTORS = ("search_tsv", "search_tsv_papers")

# Also run by the tests' scratch schemas (tests/postgres.py fresh_schema),
# after the CONFIG_SQL of 0006. Everything goes into the current schema.
CONFIG_SQL = [
    # No StopWords parameter: the stemmer keeps every word.
    f"CREATE TEXT SEARCH DICTIONARY {_STEMMER} (TEMPLATE = pg_catalog.snowball, Language = english)",
    f"CREATE TEXT SEARCH CONFIGURATION {ALL_WORDS} (COPY = {STEMMED})",
    f"ALTER TEXT SEARCH CONFIGURATION {ALL_WORDS} "
    f"ALTER MAPPING FOR asciiword, asciihword, hword_asciipart WITH {_STEMMER}",
    f"ALTER TEXT SEARCH CONFIGURATION {ALL_WORDS} "
    f"ALTER MAPPING FOR hword, hword_part, word WITH public.unaccent, {_STEMMER}",
]


def _regenerate(old: str, new: str) -> None:
    """Regenerate each stemmed vector with configuration *old* replaced by *new*,
    keeping its indexes."""
    bind = op.get_bind()
    for column in VECTORS:
        expression = bind.execute(text(
            "SELECT generation_expression FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'bids_datasets' "
            "AND column_name = :column"), {"column": column}).scalar_one()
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


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    for statement in CONFIG_SQL:
        op.execute(statement)
    _regenerate(STEMMED, ALL_WORDS)


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    _regenerate(ALL_WORDS, STEMMED)
    op.execute(f"DROP TEXT SEARCH CONFIGURATION {ALL_WORDS}")
    op.execute(f"DROP TEXT SEARCH DICTIONARY {_STEMMER}")
