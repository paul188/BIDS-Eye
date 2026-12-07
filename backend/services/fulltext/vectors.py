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
(declared in backend/vocabulary/text_search/text_sources.py, which builds the SQL of the
generated columns).

search_tsv_papers is search_tsv plus, at weight D, the title, abstract and
keywords of the papers the dataset names as its own (TEXT_SEARCH_PAPERS,
papers_enabled). search_tsv_exact and search_tsv_exact_papers hold the same
text without stemming, for words that must match in the form asked for
(TEXT_SEARCH_EXACT, exact_enabled).
How a search uses them: services/fulltext/text_search.py.
"""

from __future__ import annotations

from vocabulary.text_search import text_sources

from services.schema import tables
from services.schema.tables import datasets

# 'english' and 'simple' with accents removed first, as a question is folded
# (backend/vocabulary/text_search/text_fold.py; migration 0006 creates them).
TS_CONFIG = text_sources.STEMMED_CONFIG
# How the stemmed vectors read a dataset's text: TS_CONFIG without stop words
# dropped (migration 0007), so the text keeps "down" in "Down syndrome". A
# query still uses TS_CONFIG and drops them; the stemmer is the same, and the
# positions count the dropped words, so its words match as before. For
# to_tsvector() and ts_headline() of a dataset's own text.
TEXT_CONFIG = text_sources.STORED_CONFIG
FTS_COLUMN = datasets.c.search_tsv.name
PAPER_FTS_COLUMN = datasets.c.search_tsv_papers.name
PAPERS_ENV = tables.PAPERS_FLAG
# The vectors without stemming, for words that must match in the form asked for.
EXACT_TS_CONFIG = text_sources.EXACT_CONFIG
# The configurations a stored query may name: 'english' and 'simple' too, in
# SQL saved before migration 0006 (open searches' later pages).
TS_CONFIGS = frozenset({TS_CONFIG, EXACT_TS_CONFIG, "english", "simple"})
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

