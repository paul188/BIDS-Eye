"""
services/database_stats/database_stats.py
-------------------------------
What the catalogue database holds: counts and names, kept in memory so that a
search need not ask the database for them.

The structure is fixed: the tables and columns the search reads are declared
in services/schema/tables.py, and services/schema/check.py stops startup when
the database lacks one of them. What changes with every crawl is how full
they are, and DatabaseStats keeps that in four parts:

  coverage   ColumnCoverage: per optional bids_datasets column
             (tables.OPTIONAL_DATASET_COLUMNS), how many datasets fill it.
             Only the counts: which columns the search then uses is decided
             in services/translate/optional_columns.py.
  precomputed
             PrecomputedTables: whether the per-dataset tables that
             post_crawl.py computes from bids_objects (its "summaries" step)
             are ready: bids_dataset_facets covers every dataset that has
             files, bids_datasets.n_subjects is filled. The executed SQL then
             reads them instead of bids_objects
             (sql_rewriter._use_precomputed). A crawl adds datasets before
             post_crawl.py fills them in, so this can switch off and on.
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
  names      Names: the institution names of the datasets and the places and
             institutions of their sites, as lists. Names in a question are
             matched against them (backend/vocabulary/institution_index.py,
             backend/vocabulary/place_index.py). Those two indexes are rebuilt when a load
             finds the lists changed, so a name a crawl adds can be asked for
             after the next load.

The backend uses one shared instance, database_stats. start() checks the schema
and reads all four at startup; refresh_if_stale() reads them again before a
search once they are REFRESH_SECONDS old. Each part is replaced whole, so a
search never sees half of a reload.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field

from sqlalchemy import ColumnElement, Text, distinct, exists, func, literal, select, union_all
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession
from sqlalchemy.sql.schema import Column

import institution_index
import place_index
from services.schema.check import check_schema
from services.schema.fields import CODED_FIELDS, FILE_FIELDS, PARTICIPANT_FIELDS
from services.schema.tables import (OPTIONAL_DATASET_COLUMNS, dataset_facets, datasets, objects,
                                    participants, site_places)

log = logging.getLogger(__name__)


# ── The four parts ────────────────────────────────────────────────────────────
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
class PrecomputedTables:
    """Whether queries can read the precomputed per-dataset tables instead of bids_objects.

    Used by:
      services/translate/sql_rewriter.py       _use_precomputed: executed SQL
          reads the facets table and n_subjects instead of bids_objects
          (facets, subject_counts).
      services/sources/file_metadata.py    the datasets with the files a
          scan condition asks for, from the facets table (facets).
      services/uncertain/classify.py       the subject count of a cohort
          condition, from n_subjects (subject_counts).
      ValueCounts.read                     the facet values are read only
          while the facets table is complete (facets).
    """

    # bids_dataset_facets has rows for every dataset that has files.
    facets: bool = False
    # bids_datasets.n_subjects is filled.
    subject_counts: bool = False

    @classmethod
    async def read(cls, connection: AsyncConnection | AsyncSession, *,
                   before: PrecomputedTables) -> PrecomputedTables:
        subject_counts = select(func.count(datasets.c.n_subjects))
        uncovered = select(func.count()).select_from(datasets).where(
            ~exists().where(dataset_facets.c.dataset_id == datasets.c.id),
            exists().where(objects.c.dataset_id == datasets.c.id))
        try:
            async with connection.begin_nested():
                filled = (await connection.execute(subject_counts)).scalar_one()
                missed = (await connection.execute(uncovered)).scalar_one()
        except SQLAlchemyError as exc:
            log.warning("Checking the precomputed tables failed (%s); keeping the old state", exc)
            return before
        if missed:
            log.warning("%s misses %d datasets that have files: not used until "
                        "remote/dataset_facets.py --refresh-all fills it.",
                        dataset_facets.name, missed)
        precomputed = cls(facets=not missed, subject_counts=bool(filled))
        if precomputed != before:
            log.info("Precomputed tables: facets table %s, stored subject count %s",
                     "used" if precomputed.facets else "not used",
                     "used" if precomputed.subject_counts else "not used")
        return precomputed


@dataclass(frozen=True)
class ValueCounts:
    """Per coded field, each value and the number of datasets that have it.

    A field is missing until its table was read. "Not read" and "no dataset
    has it" call for opposite answers (do not check; reject the value), so
    callers ask loaded() first. The other parts need no such question:
    unread, they say what an empty catalogue says.

    Used by:
      services/translate/value_check.py        datatype, suffix and task
          values in generated SQL are corrected or dropped when no dataset
          has them (loaded, known_values).
      backend/llm/preprocess/catalogue.py verify_codes: vocabulary codes
          no dataset has are left out of the resolved filters
          (loaded, dataset_count).
    """

    FACET_COLUMNS = tuple(dataset_facets.c[name] for name in FILE_FIELDS)
    PARTICIPANT_COLUMNS = tuple(participants.c[name] for name in PARTICIPANT_FIELDS)
    FACET_FIELDS = FILE_FIELDS
    FIELDS = CODED_FIELDS

    counts: Mapping[str, Mapping[str, int]] = field(default_factory=dict)

    def loaded(self, field_name: str) -> bool:
        """True when the values of *field_name* were read."""
        return field_name in self.counts

    def known_values(self, field_name: str) -> Collection[str]:
        """The values of *field_name* that occur in some dataset; empty when not read."""
        return self.counts.get(field_name, {}).keys()

    def dataset_count(self, field_name: str, value: str) -> int:
        """How many datasets have *value* in *field_name*; 0 when unknown or not read."""
        return self.counts.get(field_name, {}).get(value, 0)

    @classmethod
    async def read(cls, connection: AsyncConnection | AsyncSession, *,
                   before: ValueCounts, facets: bool) -> ValueCounts:
        """One query per table. The facet fields are read only when *facets*
        (the facets table is complete) and dropped otherwise: a value of a
        dataset missing from the table would look unknown."""
        groups = [cls.PARTICIPANT_COLUMNS]
        counts = dict(before.counts)
        if facets:
            groups.insert(0, cls.FACET_COLUMNS)
        else:
            for name in cls.FACET_FIELDS:
                counts.pop(name, None)
        for columns in groups:
            read = await cls._read_counts(connection, columns, before=before)
            if read is not None:
                counts.update(read)
        log.info("Catalogue values: %s",
                 ", ".join(f"{len(counts[name])} {name}" for name in cls.FIELDS if name in counts)
                 or "none")
        return cls(counts)

    @staticmethod
    async def _read_counts(connection: AsyncConnection | AsyncSession, columns: tuple[Column, ...], *,
                           before: ValueCounts) -> dict[str, dict[str, int]] | None:
        """The values of *columns*, all of one table, and how many datasets have each."""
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
            note = "keeping the old values" if before.loaded(columns[0].name) else "not checked for now"
            log.warning("Reading %s from %s failed (%s); %s",
                        ", ".join(column.name for column in columns), table.name, exc, note)
            return None
        counts: dict[str, dict[str, int]] = {column.name: {} for column in columns}
        for name, value, datasets_with_it in rows:
            counts[name][value] = int(datasets_with_it)
        return counts


@dataclass(frozen=True)
class Names:
    """The institution and place names that occur, each list sorted.

    A list is None until it was read: the institution index then still works
    from backend/vocabulary/name_index.json (backend/vocabulary/retriever.py), and place names are searched
    as text.

    Used by:
      fill_name_indexes (below)                hands them to
          backend/vocabulary/institution_index.py and backend/vocabulary/place_index.py, which match the
          names in a question against them.
    """

    # Distinct, non-blank entries of bids_datasets.institutions.
    dataset_institutions: tuple[str, ...] | None = None
    # Distinct (city, region, country) of bids_site_places; '' for a missing one.
    site_places: tuple[tuple[str, str, str], ...] | None = None
    # Distinct ROR institution names of bids_site_places.
    site_institutions: tuple[str, ...] | None = None

    @classmethod
    async def read(cls, connection: AsyncConnection | AsyncSession, *, before: Names) -> Names:
        """Two reads: a list whose read fails stays as it was in *before*."""
        dataset_institutions = before.dataset_institutions
        try:
            async with connection.begin_nested():
                rows = (await connection.execute(
                    select(distinct(func.unnest(datasets.c.institutions))))).all()
        except SQLAlchemyError as exc:
            log.warning("Reading the institution names of %s failed (%s); %s", datasets.name, exc,
                        "using name_index.json" if dataset_institutions is None else "keeping the old names")
        else:
            dataset_institutions = tuple(sorted(name for (name,) in rows if name and name.strip()))

        places, site_institutions = before.site_places, before.site_institutions
        place = [func.coalesce(site_places.c[column], "") for column in place_index.COLUMNS]
        try:
            async with connection.begin_nested():
                place_rows = (await connection.execute(select(*place).distinct())).all()
                institution_rows = (await connection.execute(
                    select(site_places.c.institution).distinct()
                    .where(site_places.c.institution != ""))).all()
        except SQLAlchemyError as exc:
            log.warning("Reading the places of %s failed (%s); %s", site_places.name, exc,
                        "place names are searched as text" if places is None else "keeping the old places")
        else:
            places = tuple(sorted(tuple(row) for row in place_rows if any(row)))
            site_institutions = tuple(sorted(name for (name,) in institution_rows))
        return cls(dataset_institutions, places, site_institutions)


def fill_name_indexes(names: Names, before: Names) -> None:
    """Rebuild the name indexes of backend/vocabulary/ whose lists differ from *before*."""
    if names.dataset_institutions is not None and names.dataset_institutions != before.dataset_institutions:
        institution_index.set_names(names.dataset_institutions)
        log.info("Loaded %d distinct institution names for query matching",
                 len(names.dataset_institutions))
    places, institutions = names.site_places, names.site_institutions
    if (places is not None and institutions is not None
            and (places, institutions) != (before.site_places, before.site_institutions)):
        index = place_index.set_places([("institution", name) for name in institutions], places)
        log.info("Loaded %d place names for query matching", len(index))


# ── The stats ─────────────────────────────────────────────────────────────────

class DatabaseStats:
    """Coverage, precomputed tables, coded values and names of the catalogue database.

    Holds the four parts and decides when they are read again; each part
    reads itself. *on_new_names(names, before)* is called when a load read
    name lists that differ from the ones held. The shared instance passes
    fill_name_indexes; without it nothing outside the instance changes (tests).
    """

    # post_crawl.py refreshes the precomputed tables after each crawl, so a value or
    # dataset added by a crawl is missed for at most 10 minutes.
    REFRESH_SECONDS = 600

    def __init__(self, on_new_names: Callable[[Names, Names], None] | None = None) -> None:
        self.coverage = ColumnCoverage()
        self.precomputed = PrecomputedTables()
        self.values = ValueCounts()
        self.names = Names()
        self._on_new_names = on_new_names
        # time.monotonic() of the last load(), whether it succeeded or not.
        self._last_attempt: float | None = None
        # True while refresh_if_stale() is reading.
        self._refreshing = False

    def clear(self) -> None:
        """Forget everything read: no optional column, no precomputed tables, no values.

        The name lists are forgotten too, but the indexes of backend/vocabulary/ built from
        them stay as they are until the next load.
        """
        self.coverage = ColumnCoverage()
        self.precomputed = PrecomputedTables()
        self.values = ValueCounts()
        self.names = Names()

    async def start(self, engine: AsyncEngine) -> None:
        """At startup: check_schema(), then the first load()."""
        async with engine.connect() as connection:
            await check_schema(connection)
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
        """Read coverage, precomputed tables, values and names.

        A part whose read fails keeps what it held: these only decide what the
        search may use, so a failed read must not fail startup or a search.
        The facet values are read only while the facets table is complete.
        """
        self.coverage = await ColumnCoverage.read(connection, before=self.coverage)
        self.precomputed = await PrecomputedTables.read(connection, before=self.precomputed)
        self.values = await ValueCounts.read(connection, before=self.values,
                                             facets=self.precomputed.facets)
        names = await Names.read(connection, before=self.names)
        if names != self.names:
            before, self.names = self.names, names
            if self._on_new_names is not None:
                self._on_new_names(names, before)
        # Set only after the reads succeeded or failed with a database error. A
        # bug (any other exception) skips this line, so every search fails until
        # it is fixed instead of the bug going quiet for REFRESH_SECONDS.
        self._last_attempt = time.monotonic()


# The instance the backend uses: main.py starts it, search.py refreshes it.
database_stats = DatabaseStats(on_new_names=fill_name_indexes)
