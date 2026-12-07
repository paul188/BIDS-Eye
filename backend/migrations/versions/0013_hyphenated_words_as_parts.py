"""A hyphenated word is stored as its parts only.

Revision: 0013
After:    0012

PostgreSQL's parser reads "phase-encoding" as the whole word and then its
parts, and stores the whole word one position before them:
'phase-encod':2 'phase':3 'encod':4. A phrase search counts positions, so
"opposite phase-encoding" did not match opposite <-> phase <-> encoding
(lists/phrase_terms.yaml): 28 of 2,362 README mentions of listed phrases,
among them ds007345 for "diffusion opposite phase encoding".

The three configurations no longer map the whole-word token types
(asciihword, hword, numhword): the parts stay, and the positions follow the
text. No search asks for the whole word: a query spells a hyphenated word
as its parts (resting <-> state). The four vectors are regenerated.

Rewrites every row of bids_datasets (seconds for ~1,900 datasets); the old
backend keeps working on the new columns. Then rebuild bids_word_forms
(ingest/openneuro-crawler/post_crawl.py --all --only word_forms): it is
counted from search_tsv_exact and still holds the whole words.
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None

VECTORS = ("search_tsv", "search_tsv_papers", "search_tsv_exact", "search_tsv_exact_papers")
WHOLE_WORDS = "asciihword, hword, numhword"
# Each configuration with the mappings 0006 and 0007 gave the whole words.
CONFIGS = {
    "bidseye_english": ("pg_catalog.english_stem", "public.unaccent, pg_catalog.english_stem"),
    "bidseye_english_all": ("bidseye_english_stem", "public.unaccent, bidseye_english_stem"),
    "bidseye_simple": ("pg_catalog.simple", "public.unaccent, pg_catalog.simple"),
}

# Also run by the tests' scratch schemas (tests/postgres.py fresh_schema),
# after the CONFIG_SQL of 0006 and 0007.
CONFIG_SQL = [f"ALTER TEXT SEARCH CONFIGURATION {config} DROP MAPPING FOR {WHOLE_WORDS}"
              for config in CONFIGS]


def _regenerate() -> None:
    """Recompute each vector with its own expression, keeping its indexes:
    a stored generated column is not recomputed when a configuration changes."""
    bind = op.get_bind()
    for column in VECTORS:
        expression = bind.execute(text(
            "SELECT generation_expression FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'bids_datasets' "
            "AND column_name = :column"), {"column": column}).scalar_one()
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
    _regenerate()


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    for config, (ascii_dictionaries, dictionaries) in CONFIGS.items():
        op.execute(f"ALTER TEXT SEARCH CONFIGURATION {config} "
                   f"ADD MAPPING FOR asciihword WITH {ascii_dictionaries}")
        op.execute(f"ALTER TEXT SEARCH CONFIGURATION {config} ADD MAPPING FOR hword WITH {dictionaries}")
        op.execute(f"ALTER TEXT SEARCH CONFIGURATION {config} ADD MAPPING FOR numhword WITH pg_catalog.simple")
    _regenerate()
