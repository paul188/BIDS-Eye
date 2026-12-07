"""
services/schema/tables.py
-------------------------
The catalogue tables the search reads, and the two the indexing runs write,
declared once, so code names them through these objects instead of writing
table and column names as strings.

The database gets all of them from the Alembic migrations
(backend/migrations/). They are declared in two places:

  BIDS-SQL's models (db/models.py): bids_datasets with its core columns,
  bids_objects, bids_participants. They are taken from there (datasets,
  objects, participants).

  Here: more columns on bids_datasets (search vectors, OpenNeuro fields,
  summaries) and the tables bids_dataset_facets, bids_word_forms,
  bids_papers, bids_dataset_papers, bids_derivatives, bids_dataset_sites
  and bids_site_places. The columns are added to BIDS-SQL's bids_datasets
  table with db.extensions.extend, so datasets has both kinds; the tables
  are declared here (dataset_facets, word_forms, papers, dataset_papers,
  derivatives, dataset_sites, site_places).
  Each names the migration that creates it, and check_schema
  (services/schema/check.py) compares them with the database at
  startup.

  Also here: bids_dataset_facts and bids_text_embeddings (INDEXING_TABLES),
  which services/indexing/ writes and the search does not read. They are
  checked like the others, at startup and before an indexing run, but are
  not CATALOGUE_TABLES: no evidence, chips or SQL-model schema names them.

  And bids_sidecar_values (REWRITE_TABLES): the search reads it, but only
  where sql_rewriter._use_precomputed puts it in place of bids_objects. The
  SQL model, the chips and the evidence see the file conditions as written.

A flag is a switch (services/switches.py) that turns an optional search
feature on. Two matter here, PAPERS_FLAG and EXACT_FLAG. A column or table that
names a flag is needed only while that flag is on; the others are always
needed.

Each table also records what its rows describe (About), and each text column
which text it holds (TextKind). Code that needs a word or an evidence source
per table reads those instead of listing the tables again.

A column of bids_datasets also records whether it is optional (a database
may have it nearly empty, so the search uses it only where it is filled:
OPTIONAL_DATASET_COLUMNS) and how a result card names one of its values
(card_label). What the SQL model is told about a column is in
search_pipeline/compile/prompt/schema_ddl.py, which fails on a column not declared
here.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, NamedTuple, cast

from sqlalchemy import (BigInteger, Boolean, Column, DateTime, Double, Integer, MetaData,
                        Table, Text)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, REAL, TSVECTOR, UUID
from sqlalchemy.types import TypeEngine

from db.extensions import extend
from db.models import BIDSDataset, BIDSObject, BIDSParticipant

from services.switches import Switch


# ── Flags ────────────────────────────────────────────────────────────────────

# Text matches also search the text of the papers a dataset names.
PAPERS_FLAG = Switch.TEXT_SEARCH_PAPERS
# Words whose form is decided must match in that form.
EXACT_FLAG = Switch.TEXT_SEARCH_EXACT


# ── What each declaration records ────────────────────────────────────────────

# Keys of Column.info and Table.info, dicts SQLAlchemy keeps but never reads.
# For check_schema:
MIGRATION = "migration"
FLAG = "flag"
# For the evidence and the chips:
ABOUT = "about"   # of a table: its About
TEXT = "text"     # of a column: its TextKind
LABEL_IN_TEXT = "label_in_text"   # of a column: an uploader label that search_tsv also holds
LABEL = "label"   # of a column: how a card names one of its values, e.g. 'diagnosis label'
SHOWN_AS = "shown_as"        # of a column: the word a filter chip names it by
VOCABULARY = "vocabulary"    # of a column: the value_mappings.yaml section naming its values
SORTED_AS = "sorted_as"      # of a column: the SortWords a sort chip says its order in
# For the search and the schema shown to the SQL model:
OPTIONAL = "optional"   # of a column: used only where the database fills it
# For the schema shown to the SQL model:
REFERS_TO = "refers_to"   # of a column: the column of another table it holds


class SortWords(NamedTuple):
    """How a sort chip says rows are ordered by a column."""
    descending: str
    ascending: str


class About(str, Enum):
    """What the rows of a table describe."""
    DATASET = "dataset"
    PARTICIPANTS = "participants"
    FILES = "files"
    DERIVATIVES = "derivatives"
    SITES = "sites"
    PAPERS = "papers"
    WORD_FORMS = "word_forms"


class TextKind(str, Enum):
    """Which text a text column of bids_datasets holds."""
    TEXT = "text"                        # name, description, study fields and README together
    TEXT_AND_PAPERS = "text_and_papers"  # TEXT plus the dataset's papers
    README = "readme"
    SHORT_TEXT = "short_text"            # the name or the description


# The Alembic revision (backend/migrations/versions/) that creates the
# declarations below. A later column or table names its own revision.
_BASELINE = "0001"
# 0003_dataset_snapshot.py: the snapshot each dataset was indexed from.
_SNAPSHOT = "0003"
# 0009_text_embeddings.py: bids_text_embeddings.
_TEXT_EMBEDDINGS = "0009"
# 0010_sidecar_values.py: bids_sidecar_values.
_SIDECAR_VALUES = "0010"
# 0011_subject_recordings.py: bids_subject_recordings.
_SUBJECT_RECORDINGS = "0011"
# 0015_ror_names.py: bids_ror_names.
_ROR_NAMES = "0015"


def _created_by(migration: str, flag: str | None = None) -> dict[str, str]:
    """The info of a column or table that the Alembic revision *migration* creates.

    With a *flag*, check_schema requires it only while that flag is on.
    """
    info = {MIGRATION: migration}
    if flag:
        info[FLAG] = flag
    return info


def _migration_column(name: str, type_: TypeEngine[Any] | type[TypeEngine[Any]], migration: str,
                      flag: str | None = None, text: TextKind | None = None,
                      label_in_text: bool = False, optional: bool = False,
                      label: str | None = None, shown_as: str | None = None) -> Column[Any]:
    """A column to add to bids_datasets; *migration* and *flag* as in _created_by,
    *optional*, *label* and *shown_as* as OPTIONAL, LABEL and SHOWN_AS."""
    info: dict[str, Any] = _created_by(migration, flag)
    if text:
        info[TEXT] = text
    if label_in_text:
        info[LABEL_IN_TEXT] = True
    if optional:
        info[OPTIONAL] = True
    if label:
        info[LABEL] = label
    if shown_as:
        info[SHOWN_AS] = shown_as
    return Column(name, type_, info=info)


# ── Tables from db/models.py, columns unchanged ──────────────────────────────

objects = cast(Table, BIDSObject.__table__)
objects.info[ABOUT] = About.FILES
participants = cast(Table, BIDSParticipant.__table__)
participants.info[ABOUT] = About.PARTICIPANTS


# ── Columns the migrations add to bids_datasets ──────────────────────────────

# bids_datasets: the columns of db/models.py plus the ones added here.
datasets = extend(
    BIDSDataset,
    # Full-text search vectors, GENERATED: PostgreSQL recomputes them on every write.
    # Stemmed dataset text: A name, B study fields, C llm_profile, D readme_text.
    _migration_column("search_tsv", TSVECTOR, _BASELINE, text=TextKind.TEXT),
    # search_tsv plus the primary papers' title, abstract and keywords; only to match.
    _migration_column("search_tsv_papers", TSVECTOR, _BASELINE, PAPERS_FLAG, TextKind.TEXT_AND_PAPERS),
    # search_tsv unstemmed, so "ageing" does not also match "age".
    _migration_column("search_tsv_exact", TSVECTOR, _BASELINE, EXACT_FLAG, TextKind.TEXT),
    # search_tsv_papers unstemmed.
    _migration_column("search_tsv_exact_papers", TSVECTOR, _BASELINE, EXACT_FLAG, TextKind.TEXT_AND_PAPERS),

    # Per-dataset summary of bids_objects: its number of distinct subjects, so
    # "How many subjects does this dataset have?" needs no count over its files.
    # Filled by post_crawl.py after each crawl (ingest/openneuro-crawler/remote/
    # dataset_facets.py); startup checks it (services/schema/precomputed.py).
    _migration_column("n_subjects", Integer, _BASELINE),

    # From the OpenNeuro API; "uploader" fields are free text, often empty.
    # Sanitised README of the latest snapshot.
    _migration_column("readme_text", Text, _BASELINE, text=TextKind.README, optional=True),
    # Uploader's diagnosis status, e.g. 'Healthy / Control': free text, not codes.
    _migration_column("dx_status", Text, _BASELINE, label_in_text=True, optional=True,
                      label="diagnosis label", shown_as="Uploader's diagnosis"),
    # Uploader's research topic.
    _migration_column("study_domain", Text, _BASELINE, label_in_text=True, optional=True,
                      label="study domain"),
    # Uploader's study design, e.g. 'Event-related', 'Within-subject';
    # longitudinal or cross-sectional is study_longitudinal.
    _migration_column("study_design", Text, _BASELINE, label_in_text=True, optional=True,
                      label="study design", shown_as="Study design"),
    # Uploader's species, e.g. 'Human', 'Mouse'.
    _migration_column("species", Text, _BASELINE, optional=True, label="species label"),
    # Uploader's 'Cross-Sectional', 'Longitudinal', …
    _migration_column("study_longitudinal", Text, _BASELINE, optional=True),
    # Uploader's senior author.
    _migration_column("senior_author", Text, _BASELINE, optional=True),
    # When the dataset went public.
    _migration_column("publish_date", DateTime(timezone=True), _BASELINE, optional=True),
    # Whether it has been processed on brainlife.io.
    _migration_column("on_brainlife", Boolean, _BASELINE, optional=True),
    # Download count of the latest snapshot.
    _migration_column("downloads", Integer, _BASELINE, optional=True),
    # View count of the latest snapshot.
    _migration_column("views", Integer, _BASELINE, optional=True),
    # Youngest reported participant age in years; ages outside 0-120 dropped.
    _migration_column("age_min", Double, _BASELINE, optional=True),
    # Oldest reported participant age in years; ages outside 0-120 dropped.
    _migration_column("age_max", Double, _BASELINE, optional=True),
    # Size of the latest snapshot in bytes.
    _migration_column("size_bytes", BigInteger, _BASELINE, optional=True),
    # Why OpenNeuro deprecated the dataset; NULL while it is fine.
    _migration_column("deprecated_reason", Text, _BASELINE),

    # Every InstitutionName in the dataset's sidecar JSON files.
    _migration_column("institutions", ARRAY(Text), _BASELINE, optional=True, shown_as="Institution"),

    # Written by an LLM; read by the API itself, never by generated SQL.
    # Short README profile in standard terms; in search_tsv and read by the re-ranker.
    _migration_column("llm_profile", Text, _BASELINE),
    # The studied conditions named in the README, comma-separated; in search_tsv at weight B.
    _migration_column("llm_conditions", Text, _BASELINE),
    # What the profile was made from (prompt version, model, source hash), so a
    # rerun skips a dataset whose input is unchanged (services/indexing/readme_profile.py).
    _migration_column("llm_profile_meta", JSONB, _BASELINE),
    # Title, abstract and keywords of the dataset's own papers; only in search_tsv_papers.
    _migration_column("paper_text", Text, _BASELINE, PAPERS_FLAG),
    # How the primary paper relates to the dataset, with evidence quote and shown flag.
    _migration_column("paper_relation", JSONB, _BASELINE),
    # Two or three sentences, only where README and description are under 500 chars.
    _migration_column("dataset_summary", Text, _BASELINE),

    # Crawler bookkeeping, never read by the search: the OpenNeuro snapshot the
    # files were indexed from, when, and by which version of the indexing code
    # (ingest/openneuro-crawler/snapshot_plan.py).
    _migration_column("snapshot_tag", Text, _SNAPSHOT),
    _migration_column("snapshot_hexsha", Text, _SNAPSHOT),
    _migration_column("files_indexed_at", DateTime(timezone=True), _SNAPSHOT),
    _migration_column("indexer_version", Integer, _SNAPSHOT),
)
datasets.info[ABOUT] = About.DATASET
# BIDS-SQL's own text columns.
for _column in (datasets.c.name, datasets.c.description_text):
    _column.info[TEXT] = TextKind.SHORT_TEXT
# BIDS-SQL's columns a filter chip names.
for _column, _shown_as in ((datasets.c.name, "Name"), (datasets.c.source_type, "Source"),
                           (datasets.c.authors, "Author"), (datasets.c.license, "License"),
                           (datasets.c.doi, "DOI"), (datasets.c.funding, "Funding")):
    _column.info[SHOWN_AS] = _shown_as
datasets.c.source_type.info[VOCABULARY] = "source_type"
# The columns a sort chip says the order of.
for _column, _sorted_as in (
        (objects.c.subject, SortWords("most participants first", "fewest participants first")),
        (participants.c.participant_id, SortWords("most participants first", "fewest participants first")),
        (datasets.c.size_bytes, SortWords("largest size first", "smallest size first")),
        (datasets.c.publish_date, SortWords("newest first", "oldest first")),
        (datasets.c.downloads, SortWords("most downloaded first", "least downloaded first")),
        (datasets.c.views, SortWords("most viewed first", "least viewed first")),
        (datasets.c.name, SortWords("by name, Z–A", "by name"))):
    _column.info[SORTED_AS] = _sorted_as


# ── Tables the migrations add ────────────────────────────────────────────────

metadata = MetaData()


def _dataset_id(**options: Any) -> Column[Any]:
    """The bids_datasets.id a row belongs to.

    These tables declare no keys (they are for queries only), so the column
    records what it refers to in its info.
    """
    return Column("dataset_id", UUID(as_uuid=True), info={REFERS_TO: datasets.c.id}, **options)


def referred_column(column: Column[Any]) -> Column[Any] | None:
    """The column of another table that *column* holds, or None.

    From the foreign key where the table declares one (BIDS-SQL's models),
    else from REFERS_TO.
    """
    for key in column.foreign_keys:
        return key.column
    return cast("Column[Any] | None", column.info.get(REFERS_TO))


# Per-dataset summary of bids_objects: one row per dataset and (datatype,
# suffix, task) it has files for, ~21,000 rows instead of 2.7 million. The
# search reads it instead of the files ("Which datasets have BOLD fMRI
# files?"; sql_rewriter._use_precomputed). Filled by post_crawl.py after each
# crawl (ingest/openneuro-crawler/remote/dataset_facets.py); startup checks it
# (services/schema/precomputed.py).
dataset_facets = Table(
    "bids_dataset_facets", metadata,
    _dataset_id(),
    # BIDS datatype folder, e.g. 'anat', 'func', 'eeg'.
    Column("datatype", Text),
    # BIDS suffix, e.g. 'T1w', 'bold', 'events'.
    Column("suffix", Text),
    # BIDS task label, e.g. 'rest'; NULL for files without a task.
    Column("task", Text),
    info=_created_by(_BASELINE) | {ABOUT: About.FILES},
)

# Every word form in the catalogue's text with its stem: shows which forms a
# stem merges. Filled after each crawl (post_crawl.py, step word_forms).
word_forms = Table(
    "bids_word_forms", metadata,
    # The word as it appears in the text, e.g. 'ageing'.
    Column("form", Text, primary_key=True),
    # Its 'english' stem, e.g. 'age'.
    Column("stem", Text),
    # How many datasets contain the form.
    Column("ndoc", Integer),
    info=_created_by(_BASELINE, EXACT_FLAG) | {ABOUT: About.WORD_FORMS},
)

# One row per paper a dataset names, from Europe PMC, bioRxiv, arXiv or
# OpenAlex. Filled by ingest/backfill/backfill_papers.py.
papers = Table(
    "bids_papers", metadata,
    Column("id", BigInteger, primary_key=True),
    # doi:…, pmid:…, pmcid:… or arxiv:…; unique.
    Column("paper_key", Text),
    # The published version's DOI; preprint_doi for the preprint.
    Column("doi", Text, info={SHOWN_AS: "DOI"}),
    Column("preprint_doi", Text),
    Column("pmid", Text),
    Column("pmcid", Text),
    Column("arxiv_id", Text),
    Column("title", Text),
    Column("abstract", Text),
    Column("year", Integer),
    Column("journal", Text),
    # True when no published version is known.
    Column("is_preprint", Boolean),
    Column("authors", ARRAY(Text), info={SHOWN_AS: "Author"}),
    # Medical Subject Headings; mesh_major the main ones.
    Column("mesh_terms", ARRAY(Text)),
    Column("mesh_major", ARRAY(Text)),
    Column("keywords", ARRAY(Text)),
    Column("is_open_access", Boolean),
    Column("license", Text, info={SHOWN_AS: "License"}),
    # Where the record came from: europepmc, biorxiv, medrxiv, arxiv, openalex.
    Column("source", Text),
    Column("fetched_at", DateTime(timezone=True)),
    info=_created_by(_BASELINE) | {ABOUT: About.PAPERS},
)

# Which dataset names which paper, and in which role.
dataset_papers = Table(
    "bids_dataset_papers", metadata,
    _dataset_id(primary_key=True),
    # bids_papers.id.
    Column("paper_id", BigInteger, primary_key=True),
    # 'primary', 'related', 'tool' or 'reuse'.
    Column("role", Text),
    # Why the link has that role.
    Column("role_reason", Text),
    # Where the link was read: associated, references, acknowledge, readme, reuse_field.
    Column("sources", ARRAY(Text)),
    # The reference string the link was read from.
    Column("raw_ref", Text),
    # Order within the dataset, most trusted first.
    Column("position", Integer),
    info=_created_by(_BASELINE) | {ABOUT: About.PAPERS},
)

# One row per processed version of a dataset. Filled by
# ingest/backfill/backfill_dataset_links.py and the crawler.
derivatives = Table(
    "bids_derivatives", metadata,
    Column("id", BigInteger, primary_key=True),
    _dataset_id(),
    # Normalised pipeline: 'fmriprep', 'mriqc', 'freesurfer', … 'unspecified'.
    Column("pipeline", Text),
    # The pipeline as the source names it, and its version (GeneratedBy).
    Column("pipeline_name", Text),
    Column("pipeline_version", Text),
    # 'openneuro_derivatives' or 'in_dataset'.
    Column("source", Text),
    # s3://openneuro-derivatives/… or derivatives/<folder>.
    Column("location", Text),
    # sub-* folders in the derivative.
    Column("n_subjects", Integer),
    Column("fetched_at", DateTime(timezone=True)),
    info=_created_by(_BASELINE) | {ABOUT: About.DERIVATIVES},
)

# One row per collection site name a dataset gives, and its evidence.
dataset_sites = Table(
    "bids_dataset_sites", metadata,
    Column("id", BigInteger, primary_key=True),
    _dataset_id(),
    # The name or statement as found.
    Column("name_raw", Text),
    # 'dicom' (scanner headers) or 'ethics_board' (approvals).
    Column("source", Text),
    # Research Organization Registry id, once resolved.
    Column("ror_id", Text),
    # The quote, where the source is prose.
    Column("evidence", Text),
    info=_created_by(_BASELINE) | {ABOUT: About.SITES},
)

# Where the names of bids_dataset_sites are: each raw name matched to the
# Research Organization Registry (ROR), one row per matched organisation.
# Kept current by the crawler (remote/site_places.py).
site_places = Table(
    "bids_site_places", metadata,
    # bids_dataset_sites.name_raw, as stored.
    Column("name_raw", Text, primary_key=True),
    # https://ror.org/…; '' when checked and not matched.
    Column("ror_id", Text, primary_key=True),
    # ROR display name.
    Column("institution", Text, info={SHOWN_AS: "Institution"}),
    Column("city", Text, info={SHOWN_AS: "Location"}),
    # State, province or Land, e.g. 'North Rhine-Westphalia'.
    Column("region", Text, info={SHOWN_AS: "Location"}),
    Column("country", Text, info={SHOWN_AS: "Location"}),
    # ISO 3166-1 alpha-2.
    Column("country_code", Text),
    Column("lat", Double),
    Column("lng", Double),
    Column("matched_at", DateTime(timezone=True)),
    info=_created_by(_BASELINE) | {ABOUT: About.SITES},
)


# ── Tables the indexing runs write ────────────────────────────────────────────

# The conditions and paradigms the README profile names, one row per (fact,
# code), or one without a code. Written by
# services/indexing/readme_profile_runner.py, with llm_profile.
dataset_facts = Table(
    "bids_dataset_facts", metadata,
    Column("id", BigInteger, primary_key=True),
    _dataset_id(),
    # 'condition', 'paradigm', 'stimulus' or 'design' (readme_profile.FactKind; 0012
    # added the last two).
    Column("kind", Text),
    # The fact as the README names it.
    Column("term", Text),
    # Of a condition: 'patients', 'controls', 'measured', ... (readme_profile.ROLES).
    Column("role", Text),
    # The vocabulary code the term resolved to; NULL when none.
    Column("code", Text),
    Column("score", REAL),
    # The README quote the fact was read from; verified when it was found there.
    Column("evidence", Text),
    Column("verified", Boolean),
    info=_created_by(_BASELINE),
)

# One vector per dataset, text source and model. Written by
# services/indexing/text_embeddings.py; a sketch, nothing reads it yet.
text_embeddings = Table(
    "bids_text_embeddings", metadata,
    _dataset_id(primary_key=True),
    # The bids_datasets column the text comes from, e.g. 'llm_profile'.
    Column("source", Text, primary_key=True),
    # The embedding model, e.g. 'BAAI/bge-small-en-v1.5'.
    Column("model", Text, primary_key=True),
    # Hash of model and text: a rerun embeds only what changed.
    Column("text_sha", Text),
    # Of unit length.
    Column("vector", ARRAY(REAL)),
    Column("embedded_at", DateTime(timezone=True)),
    info=_created_by(_TEXT_EMBEDDINGS),
)

# The sidecar values of the files, one row per distinct (dataset, datatype,
# suffix, task, key, value), for the keys the search compares
# (services/schema/sidecar_fields.py). A condition on one sidecar key reads
# these rows instead of the JSON of every file (sql_rewriter._use_precomputed).
# Filled by services/schema/sidecar_values.py after each crawl.
sidecar_values = Table(
    "bids_sidecar_values", metadata,
    _dataset_id(),
    Column("datatype", Text),
    Column("suffix", Text),
    Column("task", Text),
    # The sidecar key as the files write it, e.g. 'RecordingDuration'.
    Column("key", Text),
    # other_entities ->> key of the file, e.g. '3600.5'.
    Column("value", Text),
    info=_created_by(_SIDECAR_VALUES),
)

# What each participant was recorded with: one row per dataset, subject,
# session and kind of recording, with the number of recordings and their
# total length. Filled by services/schema/subject_recordings.py after each
# crawl; read by the recording criteria (docs/plans/Recording inventory plan.md).
subject_recordings = Table(
    "bids_subject_recordings", metadata,
    _dataset_id(),
    # bids_objects.subject: the label without 'sub-'.
    Column("subject", Text),
    # NULL when the dataset has no sessions.
    Column("session", Text),
    Column("datatype", Text),
    Column("suffix", Text),
    Column("task", Text),
    # Recordings of this kind in the session.
    Column("runs", Integer),
    # Their total length; NULL when one of them gives none.
    Column("seconds", Double),
    info=_created_by(_SUBJECT_RECORDINGS),
)


# ── Tables the crawler keeps for itself ───────────────────────────────────────

# A local copy of the Research Organization Registry: one row per name of
# each active organisation (display name, labels in other languages,
# aliases, acronyms), with its place. The crawler matches the site names of
# bids_dataset_sites against it to fill bids_site_places
# (remote/site_places.py); remote/ror_registry.py loads a ROR release.
ror_names = Table(
    "bids_ror_names", metadata,
    # institution_index.normalize() of the name: what a site name is compared by.
    Column("key", Text),
    Column("ror_id", Text),
    # 'name' (display name, label or alias) or 'acronym'.
    Column("kind", Text),
    # The rest as in bids_site_places.
    Column("institution", Text),
    Column("city", Text),
    Column("region", Text),
    Column("country", Text),
    Column("country_code", Text),
    Column("lat", Double),
    Column("lng", Double),
    # The ROR release, e.g. 'v2.16-2026-11-19'.
    Column("release", Text),
    info=_created_by(_ROR_NAMES),
)


# The tables the search reads that a migration creates or extends.
_SEARCHED_TABLES = (datasets, dataset_facets, word_forms, papers, dataset_papers, derivatives,
                    dataset_sites, site_places)

# Written by services/indexing/ and not read by the search.
INDEXING_TABLES = (dataset_facts, text_embeddings)

# Read only in place of bids_objects (sql_rewriter._use_precomputed).
REWRITE_TABLES = (sidecar_values,)

# Summaries of bids_objects per participant, not yet read by the search.
RECORDING_TABLES = (subject_recordings,)

# Written and read by the crawler only.
CRAWLER_TABLES = (ror_names,)

# What check_schema checks: in each table, the columns a migration creates.
MIGRATED_TABLES = (*_SEARCHED_TABLES, *INDEXING_TABLES, *REWRITE_TABLES, *RECORDING_TABLES, *CRAWLER_TABLES)

# Every table the search reads, declared here or taken from BIDS-SQL.
CATALOGUE_TABLES = (objects, participants, *_SEARCHED_TABLES)

# Table name -> what its rows describe. A table without an About fails here.
TABLE_ABOUT: dict[str, About] = {table.name: table.info[ABOUT] for table in CATALOGUE_TABLES}

# Text column of bids_datasets -> which text it holds.
COLUMN_TEXT: dict[str, TextKind] = {column.name: column.info[TEXT] for column in datasets.c
                                    if TEXT in column.info}

# Uploader labels of bids_datasets that search_tsv also holds
# (ingest/openneuro-crawler/remote/openneuro_metadata.py).
LABELS_IN_TEXT: frozenset[str] = frozenset(column.name for column in datasets.c
                                           if column.info.get(LABEL_IN_TEXT))

# Column name -> the word a filter chip names it by; one word per name in
# every table, or this fails.
COLUMN_SHOWN_AS: dict[str, str] = {}
for _table in CATALOGUE_TABLES:
    for _column in _table.c:
        if SHOWN_AS in _column.info and COLUMN_SHOWN_AS.setdefault(
                _column.name, _column.info[SHOWN_AS]) != _column.info[SHOWN_AS]:
            raise ValueError(f"column {_column.name} is shown as two words")

# Column name -> how a sort chip says the order by it; one per name, or this fails.
COLUMN_SORTED_AS: dict[str, SortWords] = {}
for _table in CATALOGUE_TABLES:
    for _column in _table.c:
        if SORTED_AS in _column.info and COLUMN_SORTED_AS.setdefault(
                _column.name, _column.info[SORTED_AS]) != _column.info[SORTED_AS]:
            raise ValueError(f"column {_column.name} is sorted as two orders")

# Column name -> the value_mappings.yaml section naming its values.
COLUMN_VOCABULARY: dict[str, str] = {
    column.name: column.info[VOCABULARY]
    for table in CATALOGUE_TABLES for column in table.c if VOCABULARY in column.info}

# The full-text search vectors of bids_datasets.
SEARCH_VECTORS = frozenset(column.name for column in datasets.c
                           if isinstance(column.type, TSVECTOR))

# The optional columns of bids_datasets (OPTIONAL), in declaration order.
OPTIONAL_DATASET_COLUMNS: tuple[str, ...] = tuple(column.name for column in datasets.c
                                                  if column.info.get(OPTIONAL))


def card_label(name: str) -> str:
    """How a result card names a value of the bids_datasets column *name*:
    its LABEL, else the name in words."""
    column = datasets.c.get(name)
    label = column.info.get(LABEL) if column is not None else None
    return str(label) if label else name.replace("_", " ")
