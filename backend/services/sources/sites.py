"""
services/sources/sites.py
-------------------------
Where a dataset was recorded: its sites (bids_dataset_sites, the names its
files and metadata give) and the places they were matched to
(bids_site_places: city, region, country, institution from ROR).
"""

from __future__ import annotations

from sqlglot import exp

from services.schema.tables import dataset_sites, site_places

PLACE_ROW = "sp"


def at_place(condition: exp.Expr, alias: str = "d") -> exp.Exists:
    """A site of the dataset is matched to a place for which *condition*
    holds (it reads the place row as sp: "sp.city = 'Bonn'")."""
    joined = exp.column("name_raw", table=PLACE_ROW).eq(exp.column("name_raw", table="s"))
    link = exp.column("dataset_id", table="s").eq(exp.column("id", table=alias))
    return exp.Exists(this=exp.select(exp.Literal.number(1))
                      .from_(exp.table_(dataset_sites.name, alias="s"))
                      .join(exp.table_(site_places.name, alias=PLACE_ROW), on=joined)
                      .where(exp.and_(link, condition)))
