"""Search vectors without accents, and with every word.

Revision: 0006
After:    0005

The search folds the user's words to plain letters (backend/vocabulary/
text_terms.py, _fold): "Sjögren" is searched as "sjogren". The vectors kept
the accents, so a README that wrote "Sjögren", "Ménière" or "naïve" was never
found. Both sides now drop the accents: the vectors are built with two
configurations of their own, which run the extension unaccent before the
stemmer.

    bids_english   accents stripped, stemmed, no stop words dropped
    bids_simple    accents stripped, not stemmed (simple had no stop words)

PostgreSQL's 'english' drops 127 stop words from a text, among them "down",
"who", "no", "not", "after" and "i": "Down syndrome" was stored as
"syndrome" alone, "WHO grade II" without "who", "bipolar I" as "bipolar".
bids_english keeps every word, so a search can ask for them. The positions
do not change ('english' counted the dropped words too), and a query that
leaves the stop words out, as to_tsquery('english', ...) does, matches as
before. Stemming is the same snowball stemmer.

The four generated columns are dropped and added again: a table rewrite under
an exclusive lock, a few seconds for 1,700 datasets. Searches wait meanwhile.
Afterwards refresh bids_word_forms (`python post_crawl.py --all --only
word_forms`), so the forms that had accents ("sjogren") are counted too.

The expressions are the ones in ingest/openneuro-crawler/remote/
openneuro_metadata.py and paper_store.py
(tests/migrations/test_migrations_postgres.py compares them). They are
written out here, because a revision must not change when that code does.
"""

from __future__ import annotations

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

STEMMED = "bids_english"
EXACT = "bids_simple"
_STEMMER = "bids_english_stem"
# The parser's token types for words; numbers, e-mail addresses and the like
# keep the mapping of the configuration they are copied from.
_WORD_TOKENS = "asciiword, asciihword, hword_asciipart, word, hword, hword_part"

_TABLE = "bids_datasets"


def _vector(config: str, papers: bool) -> str:
    def part(source: str, weight: str) -> str:
        return (f"setweight(to_tsvector('{config}'::regconfig, "
                f"translate({source}, '/', ' ')), '{weight}')")

    parts = [
        part("coalesce(name, '')::text", "A"),
        part("coalesce(dx_status, '') || ' ' || coalesce(study_domain, '') || ' ' || "
             "coalesce(study_design, '') || ' ' || coalesce(description_text, '') || ' ' || "
             "coalesce(llm_conditions, '')", "B"),
        part("coalesce(llm_profile, '')", "C"),
        part("coalesce(readme_text, '')", "D"),
    ]
    if papers:
        parts.append(part("coalesce(paper_text, '')", "D"))
    return " || ".join(parts)


# column → (stemmed?, with papers?)
_COLUMNS = {
    "search_tsv": (True, False),
    "search_tsv_papers": (True, True),
    "search_tsv_exact": (False, False),
    "search_tsv_exact_papers": (False, True),
}


def _rebuild_columns(stemmed: str, exact: str) -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.execute("SET LOCAL statement_timeout = 0")
    for column, (is_stemmed, papers) in _COLUMNS.items():
        expression = _vector(stemmed if is_stemmed else exact, papers)
        op.execute(f"ALTER TABLE {_TABLE} DROP COLUMN IF EXISTS {column}")
        op.execute(f"ALTER TABLE {_TABLE} ADD COLUMN {column} tsvector "
                   f"GENERATED ALWAYS AS ({expression}) STORED")
        op.execute(f"CREATE INDEX idx_{_TABLE}_{column} ON {_TABLE} USING gin ({column})")


# The two configurations. Tests that build tables of their own run these too
# (tests/postgres.py).
CONFIGURATION_STATEMENTS = (
    "CREATE EXTENSION IF NOT EXISTS unaccent",
    # The english snowball stemmer without its list of stop words.
    f"CREATE TEXT SEARCH DICTIONARY {_STEMMER} (TEMPLATE = snowball, Language = english)",
    f"CREATE TEXT SEARCH CONFIGURATION {STEMMED} (COPY = english)",
    f"ALTER TEXT SEARCH CONFIGURATION {STEMMED} "
    f"ALTER MAPPING FOR {_WORD_TOKENS} WITH unaccent, {_STEMMER}",
    f"CREATE TEXT SEARCH CONFIGURATION {EXACT} (COPY = simple)",
    f"ALTER TEXT SEARCH CONFIGURATION {EXACT} "
    f"ALTER MAPPING FOR {_WORD_TOKENS} WITH unaccent, simple",
)


def upgrade() -> None:
    for statement in CONFIGURATION_STATEMENTS:
        op.execute(statement)
    _rebuild_columns(STEMMED, EXACT)


def downgrade() -> None:
    _rebuild_columns("english", "simple")
    op.execute(f"DROP TEXT SEARCH CONFIGURATION IF EXISTS {STEMMED}")
    op.execute(f"DROP TEXT SEARCH CONFIGURATION IF EXISTS {EXACT}")
    op.execute(f"DROP TEXT SEARCH DICTIONARY IF EXISTS {_STEMMER}")
    op.execute("DROP EXTENSION IF EXISTS unaccent")
