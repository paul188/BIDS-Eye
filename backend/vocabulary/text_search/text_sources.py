"""
backend/vocabulary/text_search/text_sources.py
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

What the search and the result cards say about the text comes from here too:
which weights a name-only or short-fields search reads (NAME_WEIGHT,
SHORT_WEIGHTS, used by services/fulltext/tsquery.py), and how a card names
the texts a match came from (shown_as, used by services/evidence/).

Which texts are also embedded, to find datasets by meaning (embedded,
EMBEDDED_TEXT, used by services/indexing/text_embeddings.py): the title and
the LLM's README profile, short texts in standard terms. Not the README
itself: one vector for a long text mixes its topic with scanner settings
and file lists.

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
# (backend/vocabulary/text_search/text_fold.py; migration 0006 creates them).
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
    shown_as: str          # how a result card names it: "named in the <shown_as>"
    short: bool            # a title, label or list, not running text
    varchar: bool = False  # stored as VARCHAR, so the SQL casts it to text
    embedded: bool = False  # also stored as an embedding (services/indexing/text_embeddings.py)


# In vector order. Neighbours with the same weight are indexed as one text,
# joined by spaces (one to_tsvector call), as the migrations created them.
DATASET_TEXT: Tuple[TextSource, ...] = (
    TextSource("name", "A", Origin.UPLOADER, "title", short=True, varchar=True, embedded=True),
    TextSource("dx_status", "B", Origin.UPLOADER, "labels", short=True),
    TextSource("study_domain", "B", Origin.UPLOADER, "labels", short=True),
    TextSource("study_design", "B", Origin.UPLOADER, "labels", short=True),
    TextSource("description_text", "B", Origin.UPLOADER, "description", short=True),
    TextSource("llm_conditions", "B", Origin.LLM, "README summary", short=True),
    TextSource("llm_profile", "C", Origin.LLM, "README summary", short=False, embedded=True),
    TextSource("readme_text", "D", Origin.README, "README", short=False),
)

# Appended to DATASET_TEXT in search_tsv_papers (TEXT_SEARCH_PAPERS), as a
# text of its own even at the README's weight (paper_vector_expression).
PAPER_TEXT: Tuple[TextSource, ...] = (
    TextSource("paper_text", "D", Origin.PAPERS, "linked paper", short=False),
)


# The texts that are also embedded, in vector order.
EMBEDDED_TEXT: Tuple[TextSource, ...] = tuple(s for s in DATASET_TEXT + PAPER_TEXT if s.embedded)


def source_named(column: str) -> TextSource:
    """The text source of *column*; KeyError for a column that is none."""
    for source in DATASET_TEXT + PAPER_TEXT:
        if source.column == column:
            return source
    raise KeyError(column)


def _weights(sources: Iterable[TextSource]) -> str:
    return "".join(sorted({source.weight for source in sources}))


# The weight of the dataset's name: a tsquery word "x:A" matches the name only.
NAME_WEIGHT = _weights(s for s in DATASET_TEXT if s.column == "name")

# The weights that hold short texts only: a tsquery word "x:AB" matches
# titles, labels and lists, never running text such as the README.
SHORT_WEIGHTS = _weights(s for s in DATASET_TEXT
                         if all(o.short for o in DATASET_TEXT if o.weight == s.weight))


def at_weights(weights: str, sources: Iterable[TextSource] = DATASET_TEXT) -> Tuple[TextSource, ...]:
    """The *sources* a tsquery word labelled with *weights* ("AB") can match."""
    return tuple(source for source in sources if source.weight in weights)


def shown_as(sources: Iterable[TextSource]) -> str:
    """How a card names *sources*: "title, labels, description or README summary"."""
    names = list(dict.fromkeys(source.shown_as for source in sources))
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} or {names[-1]}"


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
