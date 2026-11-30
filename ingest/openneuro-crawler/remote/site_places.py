"""
remote/site_places.py
---------------------
Where the sites of bids_dataset_sites are (table bids_site_places): each raw
institution or ethics-board name matched to an organisation of the Research
Organization Registry (ROR), with its city, region and country. The search
reads bids_site_places for questions that name a place ("datasets from Bonn").

Names are matched locally against bids_ror_names (remote/ror_registry.py),
both sides under institution_index.normalize(), the key a question's
institution gets too: 'Mc Gill University' is 'McGill University',
'University of Tuebingen' is 'University of Tübingen'. ROR's online matching,
used before, depended on such spellings and is not asked any more. In this
order:

  1. a site that already carries a ROR id (the institutions OpenAlex gives
     for a paper's authors, remote/paper_affiliations.py): that organisation;
  2. a scanner-site code listed in backend/vocabulary/site_aliases.yaml
     (hand-checked: 'NIH_FMRIF', 'SC3T', 'Hertie-Institut');
  3. a name of exactly one organisation: the whole site name, else one of its
     comma- or semicolon-separated parts of two words or more
     ('Department of Neurosurgery, University Hospital Zurich').

Acronyms are not matched by themselves: ROR shares most of them, and even
unique ones went wrong ('CISC' was a steel institute, 'ECAT' an
environmental centre). A name no rule matches keeps the rows it has (ROR's
online matching filled them until 2026-11-30), else gets one row with
ror_id ''.

Matching is local and cheap, so every run checks every name again: a new
ROR release or alias also reaches names seen before. post_crawl.py calls
match_all() after the sites of a crawl cycle are written.

    python -m remote.site_places
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import institution_index
import yaml
from institution_index import normalize
from sqlalchemy import text

log = logging.getLogger(__name__)

ALIASES_PATH = Path(institution_index.__file__).with_name("site_aliases.yaml")
_PLACE_COLUMNS = ("institution", "city", "region", "country", "country_code", "lat", "lng")

_ALL_NAMES = text("SELECT name_raw, max(coalesce(ror_id, '')) FROM bids_dataset_sites "
                  "GROUP BY name_raw ORDER BY 1")
_REGISTRY_LOADED = text("SELECT EXISTS (SELECT 1 FROM bids_ror_names)")
_BY_KEY = text("SELECT DISTINCT ror_id FROM bids_ror_names WHERE key = :key AND kind = 'name'")
_PLACE = text(f"SELECT {', '.join(_PLACE_COLUMNS)} FROM bids_ror_names WHERE ror_id = :ror_id LIMIT 1")
_HAS_ROWS = text("SELECT EXISTS (SELECT 1 FROM bids_site_places WHERE name_raw = :name)")
_DELETE = text("DELETE FROM bids_site_places WHERE name_raw = :name")
_INSERT = text(
    "INSERT INTO bids_site_places (name_raw, ror_id, institution, city, region, country, "
    "country_code, lat, lng) VALUES (:name_raw, :ror_id, :institution, :city, :region, "
    ":country, :country_code, :lat, :lng)")


def aliases(path: Path = ALIASES_PATH) -> Dict[str, str]:
    """normalize(site name) → ROR id, from site_aliases.yaml."""
    return {normalize(name): entry["ror"] for name, entry in yaml.safe_load(path.read_text()).items()}


def name_keys(name: str) -> List[str]:
    """The keys a site name is looked up by: the whole name, then each part of two words or more."""
    keys = [normalize(name)] + [normalize(part) for part in re.split(r"[,;]", name)]
    return [k for i, k in enumerate(dict.fromkeys(keys)) if k and (i == 0 or " " in k)]


async def ror_id_for(conn: Any, name: str, given: str, known: Mapping[str, str]) -> Optional[str]:
    """The ROR id *name* is matched to (rules 1-3 above), or None."""
    if given:
        return given
    if normalize(name) in known:
        return known[normalize(name)]
    for key in name_keys(name):
        ids = (await conn.execute(_BY_KEY, {"key": key})).scalars().all()
        if len(ids) == 1:
            return ids[0]
    return None


async def match_all(conn: Any) -> Dict[str, int]:
    """Match every site name again; see the module docstring."""
    if not (await conn.execute(_REGISTRY_LOADED)).scalar():
        log.warning("bids_ror_names is empty: load a ROR release first (python -m remote.ror_registry)")
        return {"skipped": 1}
    known = aliases()
    stats = {"names": 0, "matched": 0, "kept": 0, "unmatched": 0}
    for name, given in (await conn.execute(_ALL_NAMES)).all():
        stats["names"] += 1
        ror_id = await ror_id_for(conn, name, given, known)
        place = (await conn.execute(_PLACE, {"ror_id": ror_id})).first() if ror_id else None
        if place:
            await conn.execute(_DELETE, {"name": name})
            await conn.execute(_INSERT, {"name_raw": name, "ror_id": ror_id,
                                         **dict(zip(_PLACE_COLUMNS, place))})
            stats["matched"] += 1
        elif (await conn.execute(_HAS_ROWS, {"name": name})).scalar():
            stats["kept"] += 1
        else:
            await conn.execute(_INSERT, {"name_raw": name, "ror_id": "",
                                         **dict.fromkeys(_PLACE_COLUMNS)})
            stats["unmatched"] += 1
    return stats


if __name__ == "__main__":  # pragma: no cover
    import asyncio
    import sys

    async def _main() -> int:
        from db.db import engine
        async with engine.begin() as conn:
            print(await match_all(conn))
        return 0

    logging.basicConfig(level=logging.INFO)
    sys.exit(asyncio.run(_main()))
