"""Irregular word forms meet their base word: "mice" finds "mouse".

Revision: 0015
After:    0014

The English stemmer works by rule and stores "mice" as 'mice' but "mouse" as
'mous', "stimuli" as 'stimuli' but "stimulus" as 'stimulus', "spoken" as
'spoken' but "speak" as 'speak': a search for one never found the other.
backend/vocabulary/text_search/irregular_forms.py lists 93 such forms; PostgreSQL reads
them as the synonym dictionary bidseye_irregular from
deploy/postgres/bidseye_irregular.syn, which maps each form to the stem of its
base word. The dictionary goes in front of the stemmer in both stemmed
configurations (bidseye_english for questions, bidseye_english_all for the
stored text, 0007), for the ASCII words and the ASCII parts of hyphenated
words. The exact configuration (bidseye_simple) is unchanged.

The file must be in the database server's tsearch_data directory before this
migration runs: the compose files mount it into the postgres container, which
needs recreating once for the new mount
(docker compose -f docker-compose-prod.yml up -d --no-deps postgres).
Without the file CREATE TEXT SEARCH DICTIONARY fails and nothing changes.

Refreshes the stored vectors of every row of bids_datasets (seconds for ~1,600
datasets). Then rebuild bids_word_forms
(ingest/openneuro-crawler/post_crawl.py --all --only word_forms): it groups the
catalogue's words by their stem, and "mice" now has the stem of "mouse".
"""

from __future__ import annotations

from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None

DICTIONARY = "bidseye_irregular"
# Each stemmed configuration with its stemmer (0006, 0007).
STEMMERS = {"bidseye_english": "pg_catalog.english_stem",
            "bidseye_english_all": "bidseye_english_stem"}
_TOKENS = "asciiword, hword_asciipart"

# Also run by the tests' scratch schemas (tests/postgres.py fresh_schema),
# after the CONFIG_SQL of 0006, 0007 and 0013.
CONFIG_SQL = [f"CREATE TEXT SEARCH DICTIONARY {DICTIONARY} "
              f"(TEMPLATE = pg_catalog.synonym, SYNONYMS = {DICTIONARY})"]
CONFIG_SQL += [f"ALTER TEXT SEARCH CONFIGURATION {config} ALTER MAPPING FOR {_TOKENS} "
               f"WITH {DICTIONARY}, {stemmer}" for config, stemmer in STEMMERS.items()]

# A stored generated column is recomputed only when a column it reads is
# written; name is read by all four vectors.
_REFRESH = "UPDATE bids_datasets SET name = name"


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    for statement in CONFIG_SQL:
        op.execute(statement)
    op.execute(_REFRESH)


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    for config, stemmer in STEMMERS.items():
        op.execute(f"ALTER TEXT SEARCH CONFIGURATION {config} ALTER MAPPING FOR {_TOKENS} WITH {stemmer}")
    op.execute(f"DROP TEXT SEARCH DICTIONARY {DICTIONARY}")
    op.execute(_REFRESH)
