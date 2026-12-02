"""
services/database_stats/database_stats.py
-------------------------------
What the catalogue database holds: counts and names, kept in memory so that a
search need not ask the database for them.

The structure is fixed: the tables and columns the search reads are declared
in services/schema/tables.py, and services/schema/check.py stops startup when
the database lacks one of them. What changes with every crawl is how full
they are, and DatabaseStats keeps that in three parts:

  coverage   ColumnCoverage: per optional bids_datasets column
             (tables.OPTIONAL_DATASET_COLUMNS), how many datasets fill it.
             Only the counts: which columns the search then uses is decided
             in services/translate/optional_columns.py.
  values     ValueCounts: per coded field, each value that occurs and how many
             datasets have it. A value is known when one dataset has it.
               datatype, suffix, task         from bids_dataset_facets
               diagnosis, sex, handedness     from bids_participants
             value_check.py checks the datatype, suffix and task values in
             generated SQL; preprocessing drops vocabulary codes no dataset
             has (the DB MISS warning to the SQL model). The counts grow with
             the number of distinct codes, not with the datasets: about 5,500
             values on 2026-11-21 (3,389 suffixes, 1,709 tasks, 199
             diagnoses). Free text (dx_status) and the optional participant
             columns are left out on purpose: they would grow with every
             dataset.
  institutions_and_places
             InstitutionAndPlaceNames: the institution names of the datasets
             and the places and institutions of their sites, as lists.
             Names in a question are matched against them
             (backend/vocabulary/institution_index.py,
             backend/vocabulary/place_index.py). Those two indexes are
             rebuilt when a load finds the lists changed, so a name a crawl
             adds can be asked for after the next load.

The search also reads two per-dataset summaries of bids_objects that
post_crawl.py fills (its "summaries" step): bids_dataset_facets and
bids_datasets.n_subjects. The executed SQL always reads them instead of the
files (sql_rewriter._use_precomputed). start() compares them with the files
once (check_summaries) and logs an error when they differ.

The backend uses one shared instance, database_stats. start() checks the
schema and the summaries and reads the three parts; refresh_if_stale() reads
the parts again before a search once they are REFRESH_SECONDS old. Each part is replaced whole, so a
search never sees half of a reload.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field

from sqlalchemy import ColumnElement, Text, distinct, func, literal, select, text, union_all
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession
from sqlalchemy.sql.schema import Column

import institution_index
import place_index
from services.schema.check import check_schema
from services.schema.fields import CODED_FIELDS, FILE_FIELDS, PARTICIPANT_FIELDS
from services.schema.tables import (OPTIONAL_DATASET_COLUMNS, dataset_facets, datasets, participants,
                                    site_places)

log = logging.getLogger(__name__)


# ── The three parts ───────────────────────────────────────────────────────────
# Each part reads itself: read(connection, before=...) returns the part as the
# database holds it now. A read that fails with a database error logs it and
# keeps what *before* held. Each read runs in a savepoint, so a failure leaves
# the caller's transaction usable.

@dataclass(frozen=True)
class ColumnCoverage:
    """How many of the datasets fill each optional bids_datasets column.

    Used by:
      services/translate/optional_columns.py   the only reader of the counts.
          It decides from them which columns are usable.
      Handed to it, unread, by those that apply the decision:
      services/translate/text_to_sql.py        the SQL model's schema, the
          compiled conditions of preprocessing.
      services/translate/prompt/examples.py    the few-shot examples a
          question is shown.
      services/results/rerank.py               the columns a dataset is
          described with.
      main.py, services/search/search.py       the log of the usable columns
          after a load.
    """

    total: int = 0
    filled: Mapping[str, int] = field(default_factory=dict)

    @classmethod
    async def read(cls, connection: AsyncConnection | AsyncSession, *,
                   before: ColumnCoverage) -> ColumnCoverage:
        columns = [datasets.c[name] for name in OPTIONAL_DATASET_COLUMNS]
        statement = select(func.count().label("total"),
                           *(func.count().filter(_filled(column)).label(column.name)
                             for column in columns))
        try:
            async with connection.begin_nested():
                row = (await connection.execute(statement)).mappings().one()
        except SQLAlchemyError as exc:
            log.warning("Counting the filled dataset columns failed (%s); keeping the old counts", exc)
            return before
        return cls(total=int(row["total"] or 0),
                   filled={column.name: int(row[column.name] or 0) for column in columns})


def _filled(column: Column) -> ColumnElement[bool]:
    """True for a row whose *column* holds something: not NULL, not blank, not an empty array."""
    if isinstance(column.type, ARRAY):
        return func.cardinality(column) > 0
    if isinstance(column.type, Text):
        return func.nullif(func.btrim(column), "").is_not(None)
    return column.is_not(None)


@dataclass(frozen=True)
class ValueCounts:
    """Per coded field, each value and the number of datasets that have it.

    A field is missing until its table was read. "Not read" and "no dataset
    has it" call for opposite answers (do not check; reject the value), so
    callers ask has_field() first. The other parts need no such question:
    unread, they say what an empty catalogue says.

    Used by:
      services/translate/value_check.py        datatype, suffix and task
          values in generated SQL are corrected or dropped when no dataset
          has them (has_field, values_of).
      backend/llm/preprocess/catalogue.py verify_codes: vocabulary codes
          no dataset has are left out of the resolved filters
          (has_field, dataset_count).
    Both only ask whether a value occurs; no caller uses the counts
    themselves yet.
    """

    FACET_COLUMNS = tuple(dataset_facets.c[name] for name in FILE_FIELDS)
    PARTICIPANT_COLUMNS = tuple(participants.c[name] for name in PARTICIPANT_FIELDS)
    FACET_FIELDS = FILE_FIELDS
    FIELDS = CODED_FIELDS

    counts: Mapping[str, Mapping[str, int]] = field(default_factory=dict)

    def has_field(self, field_name: str) -> bool:
        """True when *field_name* is a key of counts: its values were read. A
        field read with no values found is still there, with an empty dict."""
        return field_name in self.counts

    def values_of(self, field_name: str) -> Collection[str]:
        """The keys of counts[*field_name*]: the values some dataset has; empty when not read."""
        return self.counts.get(field_name, {}).keys()

    def dataset_count(self, field_name: str, value: str) -> int:
        """How many datasets have *value* in *field_name*; 0 when unknown or not read."""
        return self.counts.get(field_name, {}).get(value, 0)

    @classmethod
    async def read(cls, connection: AsyncConnection | AsyncSession, *,
                   before: ValueCounts) -> ValueCounts:
        """One query per table."""
        groups = [cls.FACET_COLUMNS, cls.PARTICIPANT_COLUMNS]
        counts = dict(before.counts)
        for columns in groups:
            read = await cls._read_table(connection, columns, before=before)
            if read is not None:
                counts.update(read)
        log.info("Catalogue values: %s",
                 ", ".join(f"{len(counts[name])} {name}" for name in cls.FIELDS if name in counts)
                 or "none")
        return cls(counts)

    @staticmethod
    async def _read_table(connection: AsyncConnection | AsyncSession, columns: tuple[Column, ...], *,
                           before: ValueCounts) -> dict[str, dict[str, int]] | None:
        """One query for *columns*, all of one table: each value and how many datasets have it."""
        table = columns[0].table
        assert all(column.table is table for column in columns), "columns of more than one table"
        statement = union_all(*(
            select(literal(column.name, Text), column, func.count(distinct(table.c.dataset_id)))
            .where(column.is_not(None)).group_by(column)
            for column in columns))
        try:
            async with connection.begin_nested():
                rows = (await connection.execute(statement)).all()
        except SQLAlchemyError as exc:
            note = "keeping the old values" if before.has_field(columns[0].name) else "not checked for now"
            log.warning("Reading %s from %s failed (%s); %s",
                        ", ".join(column.name for column in columns), table.name, exc, note)
            return None
        counts: dict[str, dict[str, int]] = {column.name: {} for column in columns}
        for name, value, datasets_with_it in rows:
            counts[name][value] = int(datasets_with_it)
        return counts


@dataclass(frozen=True)
class InstitutionAndPlaceNames:
    """The institution and place names that occur in the catalogue, so a
    question that names one ("datasets from Oxford") can be matched.

    Two sources:
      1. What the datasets' own files say: InstitutionName in the scan
         sidecars (bids_datasets.institutions).
      2. The sites: the institution names found for a dataset
         (bids_dataset_sites: InstitutionName in the sidecars, ethics boards
         in dataset_description.json, the authors' affiliations of its
         papers). The crawler (remote/site_places.py) looks each one up in
         ROR, the Research Organization Registry (ror.org), to get one
         official name and a city, region and country (bids_site_places).

    Each list is sorted. A list is None until it was read: the institution
    index then still works from backend/vocabulary/name_index.json
    (backend/vocabulary/retriever.py), and place names are searched as text.

    Used by:
      fill_name_indexes (below)                hands them to
          backend/vocabulary/institution_index.py and backend/vocabulary/place_index.py, which match the
          names in a question against them.
    """

    # InstitutionName as written in the datasets' sidecar JSON files
    # (bids_datasets.institutions), not normalised: 'Univ. of Oxford' and
    # 'University of Oxford' are two entries. institution_index matches
    # the words of a question against these.
    sidecar_institutions: tuple[str, ...] | None = None
    # The official names of the datasets' sites from the Research
    # Organization Registry (bids_site_places.institution).
    ror_institutions: tuple[str, ...] | None = None
    # (city, region, country) of those same ROR records; '' for a part
    # ROR does not give. place_index matches a question against these and
    # ror_institutions together.
    ror_locations: tuple[tuple[str, str, str], ...] | None = None

    @classmethod
    async def read(cls, connection: AsyncConnection | AsyncSession, *,
                   before: InstitutionAndPlaceNames) -> InstitutionAndPlaceNames:
        """Two reads: a list whose read fails stays as it was in *before*."""
        sidecar_institutions = before.sidecar_institutions
        try:
            async with connection.begin_nested():
                rows = (await connection.execute(
                    select(distinct(func.unnest(datasets.c.institutions))))).all()
        except SQLAlchemyError as exc:
            log.warning("Reading the institution names of %s failed (%s); %s", datasets.name, exc,
                        "using name_index.json" if sidecar_institutions is None else "keeping the old names")
        else:
            sidecar_institutions = tuple(sorted(name for (name,) in rows if name and name.strip()))

        ror_institutions, ror_locations = before.ror_institutions, before.ror_locations
        place = [func.coalesce(site_places.c[column], "") for column in place_index.COLUMNS]
        try:
            async with connection.begin_nested():
                place_rows = (await connection.execute(select(*place).distinct())).all()
                institution_rows = (await connection.execute(
                    select(site_places.c.institution).distinct()
                    .where(site_places.c.institution != ""))).all()
        except SQLAlchemyError as exc:
            log.warning("Reading the places of %s failed (%s); %s", site_places.name, exc,
                        "place names are searched as text" if ror_locations is None else "keeping the old places")
        else:
            ror_locations = tuple(sorted(tuple(row) for row in place_rows if any(row)))
            ror_institutions = tuple(sorted(name for (name,) in institution_rows))
        return cls(sidecar_institutions=sidecar_institutions, ror_institutions=ror_institutions,
                   ror_locations=ror_locations)


def fill_name_indexes(names: InstitutionAndPlaceNames, before: InstitutionAndPlaceNames) -> None:
    """Rebuild the name indexes of backend/vocabulary/ whose lists differ from *before*."""
    if names.sidecar_institutions is not None and names.sidecar_institutions != before.sidecar_institutions:
        institution_index.set_names(names.sidecar_institutions)
        log.info("Loaded %d distinct institution names for query matching",
                 len(names.sidecar_institutions))
    institutions, locations = names.ror_institutions, names.ror_locations
    if (institutions is not None and locations is not None
            and (institutions, locations) != (before.ror_institutions, before.ror_locations)):
        index = place_index.set_places([("institution", name) for name in institutions], locations)
        log.info("Loaded %d place names for query matching", len(index))


# ── The summaries check ───────────────────────────────────────────────────────
# bids_dataset_facets and bids_datasets.n_subjects are per-dataset summaries of
# bids_objects (2.7 million rows). The executed SQL reads them instead of the
# files, to answer "Which datasets have BOLD fMRI files?" and "How many
# subjects does this dataset have?" quickly. They are copies: a dataset whose
# summary differs from its files is found by the wrong data types or subject
# count. Same SQL as check() in ingest/openneuro-crawler/remote/dataset_facets.py.

_SUMMARIES_DIFFER = text("""
WITH truth AS (SELECT DISTINCT dataset_id, datatype, suffix, task FROM bids_objects),
     missing AS (SELECT dataset_id FROM (SELECT * FROM truth EXCEPT SELECT * FROM bids_dataset_facets) x),
     extra   AS (SELECT dataset_id FROM (SELECT * FROM bids_dataset_facets EXCEPT SELECT * FROM truth) x),
     counts  AS (SELECT d.id AS dataset_id FROM bids_datasets d
                 LEFT JOIN bids_objects o ON o.dataset_id = d.id AND o.subject IS NOT NULL
                 GROUP BY d.id, d.n_subjects
                 HAVING d.n_subjects IS DISTINCT FROM COUNT(DISTINCT o.subject))
SELECT d.accession_id FROM bids_datasets d
WHERE d.id IN (SELECT dataset_id FROM missing UNION SELECT dataset_id FROM extra
               UNION SELECT dataset_id FROM counts)
ORDER BY 1
""")

# How many accession ids the error names.
_SHOWN = 5


async def check_summaries(connection: AsyncConnection | AsyncSession) -> list[str] | None:
    """Log an error when the summaries differ from bids_objects.

    Returns the accession ids that differ, or None when the check itself
    failed. Neither stops startup: the search keeps running, and results
    for those datasets may be incomplete. About a second on production
    (2026-12-02).
    """
    try:
        async with connection.begin_nested():
            differ = [row[0] for row in await connection.execute(_SUMMARIES_DIFFER)]
    except SQLAlchemyError as exc:
        log.error("Comparing the dataset summaries with bids_objects failed (%s)", exc)
        return None
    if differ:
        log.error("%d datasets have summaries (%s, bids_datasets.n_subjects) that differ from "
                  "their files, e.g. %s. Searches by data type or subject count may miss them. "
                  "Fix: python -m remote.dataset_facets --refresh-all (in ingest/openneuro-crawler)",
                  len(differ), dataset_facets.name, ", ".join(differ[:_SHOWN]))
    return differ


# ── The stats ─────────────────────────────────────────────────────────────────

class DatabaseStats:
    """Coverage, coded values and names of the catalogue database.

    Holds the three parts and decides when they are read again; each part
    reads itself. *on_new_names(names, before)* is called when a load read
    name lists that differ from the ones held. The shared instance passes
    fill_name_indexes; without it nothing outside the instance changes (tests).
    """

    # post_crawl.py refreshes the summaries after each crawl, so a value or
    # dataset added by a crawl is missed for at most 10 minutes.
    REFRESH_SECONDS = 600

    def __init__(self, on_new_names: Callable[[InstitutionAndPlaceNames, InstitutionAndPlaceNames], None] | None = None) -> None:
        self.coverage = ColumnCoverage()
        self.values = ValueCounts()
        self.institutions_and_places = InstitutionAndPlaceNames()
        self._on_new_names = on_new_names
        # time.monotonic() of the last load(), whether it succeeded or not.
        self._last_attempt: float | None = None
        # True while refresh_if_stale() is reading.
        self._refreshing = False

    def clear(self) -> None:
        """Forget everything read: no optional column, no values.

        The name lists are forgotten too, but the indexes of backend/vocabulary/ built from
        them stay as they are until the next load.
        """
        self.coverage = ColumnCoverage()
        self.values = ValueCounts()
        self.institutions_and_places = InstitutionAndPlaceNames()

    async def start(self, engine: AsyncEngine) -> None:
        """At startup: check_schema(), check_summaries(), then the first load()."""
        async with engine.connect() as connection:
            await check_schema(connection)
            await check_summaries(connection)
            await self.load(connection)

    async def refresh_if_stale(self, connection: AsyncConnection | AsyncSession) -> None:
        """load() when the last load is REFRESH_SECONDS old.

        One search reloads at a time. A search that arrives meanwhile does not
        wait and does not read again: it uses what the catalogue holds.
        """
        if self._refreshing:
            return
        if (self._last_attempt is not None
                and time.monotonic() - self._last_attempt < self.REFRESH_SECONDS):
            return
        self._refreshing = True
        try:
            await self.load(connection)
        finally:
            self._refreshing = False

    async def load(self, connection: AsyncConnection | AsyncSession) -> None:
        """Read coverage, values and names.

        A part whose read fails keeps what it held: these only decide what the
        search may use, so a failed read must not fail startup or a search.
        """
        self.coverage = await ColumnCoverage.read(connection, before=self.coverage)
        self.values = await ValueCounts.read(connection, before=self.values)
        names = await InstitutionAndPlaceNames.read(connection, before=self.institutions_and_places)
        if names != self.institutions_and_places:
            before, self.institutions_and_places = self.institutions_and_places, names
            if self._on_new_names is not None:
                self._on_new_names(names, before)
        # Set only after the reads succeeded or failed with a database error. A
        # bug (any other exception) skips this line, so every search fails until
        # it is fixed instead of the bug going quiet for REFRESH_SECONDS.
        self._last_attempt = time.monotonic()


# The instance the backend uses: main.py starts it, search.py refreshes it.
database_stats = DatabaseStats(on_new_names=fill_name_indexes)
