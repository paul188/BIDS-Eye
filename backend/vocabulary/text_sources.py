"""
backend/vocabulary/text_sources.py
----------------------------------
The text columns of bids_datasets that the full-text search reads, declared
once: where each text comes from and the weight it is indexed at. The SQL
of the generated search vectors is built from this list
(vector_expression), so the crawler (ingest/openneuro-crawler/remote/) and
the search (backend/services/fulltext/) no longer keep their own copies.

    weight A  name                                  uploader
    weight B  dx_status, study_domain, study_design uploader
              description_text                      uploader
              llm_conditions                        LLM, from the README
    weight C  llm_profile                           LLM, from the README
    weight D  readme_text                           README
    weight D  paper_text (search_tsv_papers only)   the dataset's papers

Plain Python with no imports, so both the crawler image and the backend can
import it (installed with backend/vocabulary/, like text_terms.py).

The vectors themselves are GENERATED columns: the migrations
(backend/migrations/) create them, and
backend/tests/migrations/test_migrations_postgres.py checks that the SQL
built here matches what the database holds. Changing this list therefore
needs a migration that regenerates the columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import groupby
from typing import Iterable, Tuple

# The text search configurations: 'english' stems ("infants" → "infant"),
# 'simple' keeps every word as written (the exact vectors). The bidseye_
# versions remove accents first, as a question is folded
# (backend/vocabulary/text_fold.py; migration 0006 creates them).
STEMMED_CONFIG = "bidseye_english"
EXACT_CONFIG = "bidseye_simple"
# How the stemmed vectors read the text: STEMMED_CONFIG without its stop
# words dropped (migration 0007), so "Down syndrome" keeps "down". Queries
# use STEMMED_CONFIG and still drop them.
STORED_CONFIG = "bidseye_english_all"


class Origin(str, Enum):
    """Who wrote a text."""
    UPLOADER = "uploader"   # fields the dataset's authors filled in on OpenNeuro
    README = "readme"       # the dataset's README
    LLM = "llm"             # written by a language model at indexing time
    PAPERS = "papers"       # title, abstract and keywords of the dataset's papers


@dataclass(frozen=True)
class TextSource:
    """One text column of bids_datasets and how the search vectors index it."""
    column: str
    weight: str            # 'A' (highest) to 'D'
    origin: Origin
    varchar: bool = False  # stored as VARCHAR, so the SQL casts it to text


# In vector order. Neighbours with the same weight are indexed as one text,
# joined by spaces (one to_tsvector call), as the migrations created them.
DATASET_TEXT: Tuple[TextSource, ...] = (
    TextSource("name", "A", Origin.UPLOADER, varchar=True),
    TextSource("dx_status", "B", Origin.UPLOADER),
    TextSource("study_domain", "B", Origin.UPLOADER),
    TextSource("study_design", "B", Origin.UPLOADER),
    TextSource("description_text", "B", Origin.UPLOADER),
    TextSource("llm_conditions", "B", Origin.LLM),
    TextSource("llm_profile", "C", Origin.LLM),
    TextSource("readme_text", "D", Origin.README),
)

# Appended to DATASET_TEXT in search_tsv_papers (TEXT_SEARCH_PAPERS), as a
# text of its own even at the README's weight (paper_vector_expression).
PAPER_TEXT: Tuple[TextSource, ...] = (
    TextSource("paper_text", "D", Origin.PAPERS),
)


def _coalesced(source: TextSource) -> str:
    cast = "::text" if source.varchar else ""
    return f"coalesce({source.column}, ''){cast}"


def _weighted(sources: Iterable[TextSource], weight: str, config: str) -> str:
    # "/" becomes a space because PostgreSQL reads "ADD/ADHD" as one file path.
    text = " || ' ' || ".join(_coalesced(source) for source in sources)
    return (f"setweight(to_tsvector('{config}'::regconfig, "
            f"translate({text}, '/', ' ')), '{weight}')")


def vector_expression(sources: Iterable[TextSource], config: str = STORED_CONFIG) -> str:
    """The SQL of a search vector over *sources*, in the text search *config*.

    vector_expression(DATASET_TEXT) is search_tsv; with EXACT_CONFIG it is
    search_tsv_exact.
    """
    return " || ".join(_weighted(group, weight, config)
                       for weight, group in groupby(sources, key=lambda s: s.weight))


def paper_vector_expression(config: str = STORED_CONFIG) -> str:
    """The SQL of search_tsv_papers (search_tsv_exact_papers with EXACT_CONFIG):
    the dataset's text, then the paper text indexed on its own."""
    return f"{vector_expression(DATASET_TEXT, config)} || {vector_expression(PAPER_TEXT, config)}"


def columns(sources: Iterable[TextSource]) -> Tuple[str, ...]:
    """The column names of *sources*, in order."""
    return tuple(source.column for source in sources)
