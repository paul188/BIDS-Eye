"""
remote/ror_registry.py
----------------------
Load a release of the Research Organization Registry (ROR) into
bids_ror_names: one row per name of every active organisation (display name,
labels in other languages, aliases, acronyms) with its place. Site names are
matched against it (remote/site_places.py).

ROR publishes its whole registry as a data dump on Zenodo (CC0), about once a
month. Each name is stored under institution_index.normalize(), the key the
search also gives an institution a question names.

    python -m remote.ror_registry                      # download the newest release and load it
    python -m remote.ror_registry --csv F --release R  # load a CSV of a release already downloaded
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple

from sqlalchemy import text

from vocabulary.lookup.institution_index import normalize

log = logging.getLogger(__name__)

_RELEASES_URL = "https://zenodo.org/api/communities/ror-data/records?sort=newest&size=1"
_USER_AGENT = "bids-eye-crawler/1.0 (ror registry)"
_BATCH = 5000
# Name fields of the CSV and the kind each one is stored as.
_NAME_FIELDS = (("names.types.ror_display", "name"), ("names.types.label", "name"),
                ("names.types.alias", "name"), ("names.types.acronym", "acronym"))
_LOCATION = "locations.geonames_details."
# A value of a name field: 'en: University of Graz; de: Universität Graz'.
_LANGUAGE_PREFIX = re.compile(r"^[a-z_-]+:\s+")

_INSERT = text(
    "INSERT INTO bids_ror_names (key, ror_id, kind, institution, city, region, country, "
    "country_code, lat, lng, release) VALUES (:key, :ror_id, :kind, :institution, :city, "
    ":region, :country, :country_code, :lat, :lng, :release)")


def _values(field: str) -> List[str]:
    return [_LANGUAGE_PREFIX.sub("", v).strip() for v in (field or "").split("; ") if v.strip()]


def _number(field: str) -> Any:
    first = _values(field)[:1]
    try:
        return float(first[0]) if first else None
    except ValueError:
        return None


def name_rows(lines: Iterable[str], release: str) -> Iterator[Dict[str, Any]]:
    """bids_ror_names rows from the lines of a ROR CSV dump; active organisations only."""
    for record in csv.DictReader(lines):
        if record.get("status") != "active":
            continue
        place = {
            "ror_id": record["id"],
            "institution": (_values(record["names.types.ror_display"]) or [None])[0],
            "city": (_values(record[_LOCATION + "name"]) or [None])[0],
            "region": (_values(record[_LOCATION + "country_subdivision_name"]) or [None])[0],
            "country": (_values(record[_LOCATION + "country_name"]) or [None])[0],
            "country_code": (_values(record[_LOCATION + "country_code"]) or [None])[0],
            "lat": _number(record[_LOCATION + "lat"]),
            "lng": _number(record[_LOCATION + "lng"]),
            "release": release,
        }
        seen = set()
        for field, kind in _NAME_FIELDS:
            for name in _values(record.get(field, "")):
                key = normalize(name)
                if key and (key, kind) not in seen:
                    seen.add((key, kind))
                    yield {"key": key, "kind": kind, **place}


def download(folder: Path) -> Tuple[Path, str]:
    """The CSV of ROR's newest release, downloaded into *folder*, and the release name."""
    def get(url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.read()

    record = json.loads(get(_RELEASES_URL))["hits"]["hits"][0]
    archive = next(f for f in record["files"] if f["key"].endswith(".zip"))
    release = archive["key"].removesuffix("-ror-data.zip")
    with zipfile.ZipFile(io.BytesIO(get(archive["links"]["self"]))) as zipped:
        member = next(n for n in zipped.namelist() if n.endswith(".csv"))
        path = folder / Path(member).name
        path.write_bytes(zipped.read(member))
    return path, release


async def load(conn: Any, rows: Iterable[Dict[str, Any]]) -> int:
    """Replace the contents of bids_ror_names by *rows*, in the caller's transaction."""
    await conn.execute(text("DELETE FROM bids_ror_names"))
    count, batch = 0, []
    for row in rows:
        batch.append(row)
        if len(batch) == _BATCH:
            await conn.execute(_INSERT, batch)
            count, batch = count + len(batch), []
    if batch:
        await conn.execute(_INSERT, batch)
        count += len(batch)
    return count


if __name__ == "__main__":  # pragma: no cover
    import argparse
    import asyncio
    import sys

    async def _main() -> int:
        parser = argparse.ArgumentParser(description="Load a ROR release into bids_ror_names.")
        parser.add_argument("--csv", type=Path)
        parser.add_argument("--release")
        args = parser.parse_args()
        from db.db import engine
        with tempfile.TemporaryDirectory() as folder:
            path, release = (args.csv, args.release or args.csv.stem) if args.csv else download(Path(folder))
            with open(path, encoding="utf-8", newline="") as lines:
                async with engine.begin() as conn:
                    count = await load(conn, name_rows(lines, release))
        log.info("Loaded %d names of ROR %s", count, release)
        return 0

    logging.basicConfig(level=logging.INFO)
    sys.exit(asyncio.run(_main()))
