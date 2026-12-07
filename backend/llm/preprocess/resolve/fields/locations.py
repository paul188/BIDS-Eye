"""Locations: a city, region or country the data comes from ("datasets from Bonn").

A place stored in bids_site_places (the sites of bids_dataset_sites,
matched to ROR; backend/vocabulary/lookup/place_index.py) becomes a join on the sites, or the
place named in the dataset's short text fields:
    (EXISTS (SELECT 1 FROM bids_dataset_sites AS s JOIN bids_site_places AS sp
             ON sp.name_raw = s.name_raw
             WHERE s.dataset_id = d.id AND sp.city = 'Bonn')
     OR text_match('Bonn', 'short'))
A name that is several places ("Washington" the city and the state) joins
the sites of each. A name that is also a word of another place's name
("Mexico" in "New Mexico") gets a second condition: a dataset whose text
names that other place counts only through its sites.
    ((EXISTS (... AND sp.country = 'Mexico') OR text_match('mexico', 'short'))
     AND (EXISTS (... AND sp.country = 'Mexico') OR NOT text_match('new mexico', 'near')))
Its own top-level condition, not a NOT beside the text search: the
uncertain tier keeps a negated condition as a hard filter, so the README
of a University of New Mexico dataset is no "probable" match either, and
the chips show it as a location chip of its own (chips.py).
A place no site is in is searched in the whole dataset text, README
included, where labs often say where they scanned.
"""
from __future__ import annotations

from typing import List

from vocabulary.lookup import place_index
from vocabulary.text_search.text_terms import MODE_NEAR, MODE_SHORT

from ...filters import FilterKind
from ...plan import PlanAnswer
from ..sql_writer import Condition, SqlWriter
from .base import SearchField


class Locations(SearchField):
    kind = FilterKind.LOCATION

    def asked(self, plan: PlanAnswer) -> List[str]:
        return [t.strip() for t in plan.location_terms if t]

    def condition(self, term: str, stored: List[str], sql: SqlWriter) -> Condition:
        index = place_index.get_index()
        readings = index.readings(term)
        if not readings:
            return sql.text([term])
        sites = sql.at_place(sql.any_of(sql.is_one_of(sql.place(column), [value]) for column, value in readings))
        text_part = sql.text(list(dict.fromkeys([term] + [value for _, value in readings])), MODE_SHORT)
        if not text_part:
            return sites
        condition = sql.widen(sites, text_part)
        elsewhere = sql.text(index.foreign_names(term), MODE_NEAR)
        if elsewhere:
            return sql.all_of([condition, sql.widen(sites, sql.negate(elsewhere))])
        return condition
