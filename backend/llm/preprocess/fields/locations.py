"""Locations: a city, region or country the data comes from ("datasets from Bonn").

A place stored in bids_site_places (the sites of bids_dataset_sites,
matched to ROR; backend/vocabulary/place_index.py) becomes a join on the sites, or the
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

from typing import Collection, List, Optional

import place_index
from sql_text import sql_string
from text_terms import MODE_NEAR, MODE_SHORT, format_text_match

from .. import catalogue
from ..plan import PlanAnswer
from .base import SearchField


class Locations(SearchField):
    label = "location"

    def asked(self, plan: PlanAnswer) -> List[str]:
        return [t.strip() for t in plan.location_terms if t]

    def condition(self, term: str, stored: List[str],
                  available_columns: Collection[str]) -> Optional[str]:
        index = place_index.get_index()
        readings = index.readings(term)
        if not readings:
            return format_text_match([term])
        places = " OR ".join(f"sp.{column} = {sql_string(value)}" for column, value in readings)
        sites = catalogue.sources().sites.at_place_text(
            "d", places if len(readings) == 1 else "(" + places + ")")
        text_part = format_text_match(
            list(dict.fromkeys([term] + [value for _, value in readings])), MODE_SHORT)
        if not text_part:
            return sites
        condition = f"({sites} OR {text_part})"
        elsewhere = format_text_match(index.foreign_names(term), MODE_NEAR)
        if elsewhere:
            condition = f"({condition} AND ({sites} OR NOT {elsewhere}))"
        return condition
