"""
services/sources/sites.py
-------------------------
Where a dataset was recorded: its sites (bids_dataset_sites, the names its
files and metadata give) and the places they were matched to
(bids_site_places: city, region, country, institution from ROR).
"""

from __future__ import annotations

from services.schema.tables import dataset_sites, site_places


def at_place_text(alias: str, where: str) -> str:
    """SQL text: a site of the dataset is matched to a place for which *where*
    holds (it reads the place row as sp: "sp.city = 'Bonn'"). Only the
    filter lines the model reads use it, so it stays text."""
    return (f"EXISTS (SELECT 1 FROM {dataset_sites.name} AS s "
            f"JOIN {site_places.name} AS sp "
            f"ON sp.name_raw = s.name_raw WHERE s.dataset_id = {alias}.id "
            f"AND {where})")
