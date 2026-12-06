"""Institutions: where the data was acquired ("scanned at Stanford").

Resolved names (exact bids_datasets.institutions strings from
backend/vocabulary/lookup/institution_index.py) become an array overlap, which the GIN index on
the column serves:
    (d.institutions && ARRAY['Stanford University', ...]::text[]
     OR text_match('Stanford', 'short'))
The text part catches datasets that name the site in their title,
description or study fields but whose scans carry no InstitutionName.
README text only ranks here: README mentions of an institution are often
citations or tools ('Harvard-Oxford atlas', 'Stanford Sleepiness Scale').

An institution the stored names do not know (or a database without the
column) falls back to a full-text search that includes the README, where
labs usually describe where they scanned.

An excluded institution removes datasets with any of its stored names:
    NOT COALESCE(d.institutions && ARRAY[...]::text[], false)
(COALESCE keeps datasets without any recorded institution). Without
stored names it removes datasets that name it in their short text fields;
a README mention alone does not exclude.
"""
from __future__ import annotations

from typing import List

from vocabulary.lookup import place_index
from vocabulary.lookup.institution_index import text_alternatives
from vocabulary.text_search.text_terms import MODE_SHORT

from ...filters import FilterKind
from ...plan import PlanAnswer, CatalogueField
from ..sql_writer import Condition, SqlWriter
from .base import SearchField


class Institutions(SearchField):
    kind = FilterKind.INSTITUTION
    excluded_kind = FilterKind.NOT_INSTITUTION
    rag_field = CatalogueField.INSTITUTION

    def asked(self, plan: PlanAnswer) -> List[str]:
        return list(plan.institution_terms)

    def excluded(self, plan: PlanAnswer) -> List[str]:
        return list(plan.excluded_institution_terms)

    @staticmethod
    def _stored_names(stored: List[str], sql: SqlWriter) -> List[str]:
        """The resolved names, if the database has the column."""
        if not sql.has(CatalogueField.INSTITUTION.stored.column):
            return []
        return list(dict.fromkeys(stored))

    def excluded_condition(self, term: str, stored: List[str], sql: SqlWriter) -> Condition:
        names = self._stored_names(stored, sql)
        if names:
            return sql.not_true(sql.overlaps(sql.stored(CatalogueField.INSTITUTION), names))
        return sql.negate(sql.text(text_alternatives(term) or [term], MODE_SHORT))

    def condition(self, term: str, stored: List[str], sql: SqlWriter) -> Condition:
        names = self._stored_names(stored, sql)
        # The same institution as ROR names it, from the sites' ethics boards
        # and scanner names (bids_site_places, backend/vocabulary/lookup/place_index.py).
        ror_names = place_index.get_index().institutions(term)
        alternatives = text_alternatives(term)
        if not names and not ror_names:
            return sql.text(alternatives or [term])
        return sql.any_of([
            sql.overlaps(sql.stored(CatalogueField.INSTITUTION), names) if names else None,
            sql.at_place(sql.equals_any(sql.place("institution"), ror_names)) if ror_names else None,
            sql.text(alternatives, MODE_SHORT),
        ])
