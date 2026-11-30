"""
services/fulltext/vectors.py
----------------------------
The stored full-text vectors a search reads, and the switches that choose them.

bids_datasets.search_tsv is a stored tsvector over
    weight A  name
    weight B  dx_status, study_domain, study_design, description_text,
              llm_conditions (studied conditions read from the README)
    weight C  llm_profile (LLM-written profile, services/indexing/readme_profile.py)
    weight D  readme_text
(SEARCH_VECTOR_EXPRESSION in ingest/openneuro-crawler/remote/openneuro_metadata.py).

search_tsv_papers is search_tsv plus, at weight D, the title, abstract and
keywords of the papers the dataset names as its own (TEXT_SEARCH_PAPERS,
papers_enabled). search_tsv_exact and search_tsv_exact_papers hold the same
text without stemming, for words that must match in the form asked for
(TEXT_SEARCH_EXACT, exact_enabled).
How a search uses them: services/fulltext/text_search.py.

Texts and queries are processed with different configurations
(backend/migrations/versions/0006_unaccent_all_words.py):

    text   bids_english  accents stripped, stemmed, every word kept
           bids_simple   accents stripped
    query  english       stemmed, PostgreSQL's stop words dropped
           simple        as written

A query has no accents to strip: its words come from
backend/vocabulary/text_terms.py, which folds them ("Sjögren" → "sjogren").
The stemmer is the same, so a query word finds the text's word. The text
keeps the stop words, the query drops them; positions count the dropped
words, so a phrase query matches as before.
"""

from __future__ import annotations

from services.schema import tables
from services.schema.tables import datasets

# For to_tsquery().
TS_CONFIG = "english"
# For to_tsvector() and ts_headline() of a dataset's own text, the way the
# stored vectors read it.
TEXT_CONFIG = "bids_english"
FTS_COLUMN = datasets.c.search_tsv.name
PAPER_FTS_COLUMN = datasets.c.search_tsv_papers.name
PAPERS_ENV = tables.PAPERS_FLAG
# The vectors without stemming, for words that must match in the form asked for.
EXACT_TS_CONFIG = "simple"
EXACT_TEXT_CONFIG = "bids_simple"
EXACT_FTS_COLUMN = datasets.c.search_tsv_exact.name
EXACT_PAPER_FTS_COLUMN = datasets.c.search_tsv_exact_papers.name
EXACT_ENV = tables.EXACT_FLAG


def exact_enabled() -> bool:
    """True when words with decided forms must match in those forms.

    The unstemmed vectors and bids_word_forms must then exist (check_schema).
    Read on every call, so a one-off container can set the variable.
    """
    return EXACT_ENV.is_on()


def papers_enabled() -> bool:
    """True when positive text matches should include paper text.

    search_tsv_papers must then exist (check_schema). Read on every call, so
    a one-off container can set the variable.
    """
    return PAPERS_ENV.is_on()

