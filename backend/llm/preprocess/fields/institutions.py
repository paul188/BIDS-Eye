"""Institutions: where the data was acquired ("scanned at Stanford").

Resolved names (exact bids_datasets.institutions strings from
backend/vocabulary/institution_index.py) become an array overlap, which the GIN index on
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

from typing import Collection, List, Optional

import place_index
from institution_index import text_alternatives
from sql_text import sql_string
from text_terms import MODE_SHORT, format_text_match
from services.schema.fields import CatalogueField

from .. import catalogue
from ..plan import PlanAnswer
from .base import SearchField


def _array(names: List[str]) -> str:
    return "ARRAY[" + ", ".join(sql_string(n) for n in names) + "]::text[]"


class Institutions(SearchField):
    label = "institution"
    rag_field = CatalogueField.INSTITUTION

    def asked(self, plan: PlanAnswer) -> List[str]:
        return list(plan.institution_terms)

    def excluded(self, plan: PlanAnswer) -> List[str]:
        return list(plan.excluded_institution_terms)

    @staticmethod
    def _stored_names(stored: List[str], available_columns: Collection[str]) -> List[str]:
        """The resolved names, if the database has the column."""
        if CatalogueField.INSTITUTION.stored.column not in available_columns:
            return []
        return list(dict.fromkeys(stored))

    def excluded_condition(self, term: str, stored: List[str],
                           available_columns: Collection[str]) -> Optional[str]:
        names = self._stored_names(stored, available_columns)
        if names:
            return f"NOT COALESCE({CatalogueField.INSTITUTION.stored.ref} && {_array(names)}, false)"
        text_part = format_text_match(text_alternatives(term) or [term], MODE_SHORT)
        return f"NOT {text_part}" if text_part else None

    def condition(self, term: str, stored: List[str],
                  available_columns: Collection[str]) -> Optional[str]:
        names = self._stored_names(stored, available_columns)
        # The same institution as ROR names it, from the sites' ethics boards
        # and scanner names (bids_site_places, backend/vocabulary/place_index.py).
        ror_names = place_index.get_index().institutions(term)
        alternatives = text_alternatives(term)
        if not names and not ror_names:
            return format_text_match(alternatives or [term])
        parts = []
        if names:
            parts.append(f"{CatalogueField.INSTITUTION.stored.ref} && {_array(names)}")
        if ror_names:
            parts.append(catalogue.sources().sites.at_place_text(
                "d", f"sp.institution = ANY({_array(ror_names)})"))
        text_part = format_text_match(alternatives, MODE_SHORT)
        if text_part:
            parts.append(text_part)
        return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"
