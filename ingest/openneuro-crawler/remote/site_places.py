"""
remote/site_places.py
---------------------
Where the sites of bids_dataset_sites are (table bids_site_places):
each raw institution or ethics-board name matched to the Research Organization
Registry, with the city, region and country ROR records for it. The search
reads bids_site_places for questions that name a place ("datasets from Bonn").

A name is cleaned before it is sent (clean_name): scan files often say
'Beijing_Normal_Universtiy_0C7E54' or 'Freie UniversitÃ¤t Berlin'. A name
that is only a placeholder ('anon', 'deleted_by_bidsonym') is not sent.

Of ROR's answer, two kinds of match are kept (pick):
  1. ROR's own confident match ("chosen" in its affiliation matching).
  2. Otherwise, the one organisation whose name, label or alias is the
     cleaned name itself, ignoring case and accents. ROR does not choose
     when two candidates score the same: 'Princeton University' scores 1.0
     against both Princeton University and Princeton University Press.
     Two organisations with that exact name ('Northwestern University', US
     and Philippines) are still no match.
Its other candidates are often wrong: 'Lucas Center' scores 0.94 against a
Belgian MS centre. A name without a match is stored with ror_id '' so it is
not asked again (retry_unmatched() asks those again after a change here).

A site that already carries a ROR id (the institutions OpenAlex gives for a
paper's authors, remote/paper_affiliations.py) is looked up by that id
instead of being matched by name.

Names are matched once; post_crawl.py calls match_new() after the sites of a
crawl cycle are written. ROR's API is public and needs no key.

    python -m remote.site_places               # match every name not matched yet
    python -m remote.site_places --from-json F # import matches saved by an earlier run
    python -m remote.site_places --retry-unmatched  # ask again for names stored without a match
"""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy import text

log = logging.getLogger(__name__)

_ROR_URL = "https://api.ror.org/v2/organizations?affiliation="
_ROR_ID_URL = "https://api.ror.org/v2/organizations/"
_USER_AGENT = "bids-eye-crawler/1.0 (site places)"
# ROR allows 2,000 requests per 5 minutes; stay well below.
_PAUSE_SECONDS = 0.2
_MAX_NAME_CHARS = 500

_NEW_NAMES = text(
    "SELECT s.name_raw, max(s.ror_id) FROM bids_dataset_sites s "
    "WHERE NOT EXISTS (SELECT 1 FROM bids_site_places p WHERE p.name_raw = s.name_raw) "
    "GROUP BY s.name_raw ORDER BY 1"
)
_INSERT = text(
    "INSERT INTO bids_site_places "
    "(name_raw, ror_id, institution, city, region, country, country_code, lat, lng) "
    "VALUES (:name_raw, :ror_id, :institution, :city, :region, :country, :country_code, :lat, :lng) "
    "ON CONFLICT (name_raw, ror_id) DO NOTHING"
)


# Names that say nothing about a place. Compared after clean_name(), lower case.
_PLACEHOLDERS = {"anon", "anonymous", "anonymized", "anonymised", "deleted", "deleted by bidsonym",
                 "removed", "unknown", "none", "n/a", "na", "institution", "research", "xyz university"}
# A token with digits and hex letters only, at least 4 long: an id the scanner added
# ('0C7E54', '2773C4').
_HEX_ID = re.compile(r"(?<![A-Za-z0-9])(?=[0-9A-Fa-f]*\d)[0-9A-Fa-f]{4,}(?![A-Za-z0-9])")
# Field strength and coil power: '3T', '3.0T', '7 T', '750W'.
_SCANNER = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s?[TW](?![A-Za-z0-9])")
# German umlauts written out, in the words that occur in institution names.
_UMLAUT_WORDS = {"universitaet": "universität", "universitaets": "universitäts",
                 "universitaetsklinikum": "universitätsklinikum", "muenchen": "münchen",
                 "koeln": "köln", "tuebingen": "tübingen", "zuerich": "zürich",
                 "duesseldorf": "düsseldorf", "goettingen": "göttingen", "wuerzburg": "würzburg",
                 "luebeck": "lübeck"}
# Shortened words, with or without the full stop ('Univ.', 'Hosp').
_ABBREVIATIONS = {"univ": "university", "inst": "institute", "hosp": "hospital", "ctr": "center"}
_WORD_FIXES = _UMLAUT_WORDS | _ABBREVIATIONS


def _fix_word(match: re.Match) -> str:
    """One word with _WORD_FIXES applied, keeping a capital first letter."""
    word = match.group(1)
    fixed = _WORD_FIXES.get(word.lower())
    if fixed is None:
        return match.group(0)
    return fixed[0].upper() + fixed[1:] if word[0].isupper() else fixed


def _fix_mojibake(text: str) -> str:
    """'UniversitÃ¤t' (UTF-8 read as Latin-1) back to 'Universität'; other text unchanged."""
    if "Ã" not in text and "Â" not in text:
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def clean_name(name: str) -> str:
    """The name as ROR should be asked about it; '' when it names nothing.

    'Beijing_Normal_Universtiy_0C7E54' -> 'Beijing Normal Universtiy',
    'Freie_Universitaet' -> 'Freie Universität', 'Hospital_Univ._of_Pennsylvania'
    -> 'Hospital University of Pennsylvania', 'UVN 3.0T 750W' -> 'UVN'.
    """
    text = _fix_mojibake(name).replace("_", " ").replace("/", " ")
    text = re.sub(r"[“”„\"]", " ", text)
    text = _HEX_ID.sub(" ", text)
    text = _SCANNER.sub(" ", text)
    text = re.sub(r"\b([A-Za-z]+)\b\.?", _fix_word, text)
    text = re.sub(r"\s+", " ", text).strip(" -,;:.()")
    if not re.search(r"[^\W\d_]", text) or text.lower() in _PLACEHOLDERS:
        return ""
    return text[:_MAX_NAME_CHARS]


def _plain(text: str) -> str:
    """Lower case, accents folded, words only: for comparing names."""
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    words = re.findall(r"[a-z0-9]+", folded)
    return " ".join(words[1:] if words[:1] == ["the"] else words)


def pick(query: str, items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The matches to keep from ROR's *items* for *query* (see the module docstring)."""
    chosen = [item for item in items if item.get("chosen")]
    if chosen:
        return chosen
    wanted = _plain(query)
    same_name: Dict[str, Dict[str, Any]] = {}
    for item in items:
        organisation = item.get("organization") or {}
        names = [n.get("value") or "" for n in organisation.get("names", [])
                 if "acronym" not in (n.get("types") or [])]
        if wanted and any(_plain(n) == wanted for n in names):
            same_name[organisation.get("id") or ""] = item
    return list(same_name.values()) if len(same_name) == 1 else []


def ror_matches(name: str, timeout: float = 30.0, retries: int = 3) -> Optional[List[Dict[str, Any]]]:
    """The matches kept for *name* (pick); None when ROR cannot be reached."""
    query = clean_name(name)
    if not query:
        return []
    request = urllib.request.Request(_ROR_URL + urllib.parse.quote(query),
                                     headers={"User-Agent": _USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                items = json.load(response).get("items", [])
            return pick(query, items)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            log.warning("ROR lookup for %r failed (%s), attempt %d", query[:60], exc, attempt + 1)
            time.sleep(5 * (attempt + 1))
    return None


def ror_by_id(ror_id: str, timeout: float = 30.0, retries: int = 3) -> Optional[List[Dict[str, Any]]]:
    """The organisation with *ror_id*, as a one-item match list; None when ROR cannot be reached."""
    request = urllib.request.Request(_ROR_ID_URL + ror_id.rstrip("/").rsplit("/", 1)[-1],
                                     headers={"User-Agent": _USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return [{"chosen": True, "organization": json.load(response)}]
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return []
            log.warning("ROR id %s: HTTP %s, attempt %d", ror_id, exc.code, attempt + 1)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            log.warning("ROR id %s failed (%s), attempt %d", ror_id, exc, attempt + 1)
        time.sleep(5 * (attempt + 1))
    return None


def place_rows(name: str, matches: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """bids_site_places rows for *name*: one per matched organisation, or one empty row."""
    rows = []
    for item in matches:
        organisation = item.get("organization") or {}
        display = next((n.get("value") for n in organisation.get("names", [])
                        if "ror_display" in (n.get("types") or [])), None)
        location = ((organisation.get("locations") or [{}])[0] or {}).get("geonames_details") or {}
        rows.append({
            "name_raw": name, "ror_id": organisation.get("id") or "", "institution": display,
            "city": location.get("name"), "region": location.get("country_subdivision_name"),
            "country": location.get("country_name"), "country_code": location.get("country_code"),
            "lat": location.get("lat"), "lng": location.get("lng"),
        })
    rows = [r for r in rows if r["ror_id"]]
    if not rows:
        rows = [{"name_raw": name, "ror_id": "", "institution": None, "city": None, "region": None,
                 "country": None, "country_code": None, "lat": None, "lng": None}]
    return rows


async def new_names(conn: Any) -> List[Tuple[str, str]]:
    """(name, ROR id or '') of the site names without a row yet."""
    return [(row[0], row[1] or "") for row in await conn.execute(_NEW_NAMES)]


async def store(conn: Any, name: str, matches: Iterable[Dict[str, Any]]) -> int:
    rows = place_rows(name, matches)
    await conn.execute(_INSERT, rows)
    return len(rows)


async def match_new(conn: Any, limit: Optional[int] = None, lookup=ror_matches,
                    lookup_id=ror_by_id, pause: float = _PAUSE_SECONDS) -> Dict[str, int]:
    """Match the site names that have no row yet. Names ROR could not be asked about stay unmatched."""
    names = await new_names(conn)
    if limit is not None:
        names = names[:limit]
    stats = {"names": len(names), "matched": 0, "no_match": 0, "unreachable": 0}
    for name, ror_id in names:
        matches = lookup_id(ror_id) if ror_id else lookup(name)
        if matches is None:
            stats["unreachable"] += 1
            continue
        await store(conn, name, matches)
        stats["matched" if matches else "no_match"] += 1
        if pause:
            time.sleep(pause)
    return stats


_UNMATCHED = text(
    "SELECT p.name_raw FROM bids_site_places p WHERE p.ror_id = '' "
    "AND NOT EXISTS (SELECT 1 FROM bids_dataset_sites s "
    "                WHERE s.name_raw = p.name_raw AND coalesce(s.ror_id, '') <> '') "
    "ORDER BY 1"
)
_DELETE_UNMATCHED = text("DELETE FROM bids_site_places WHERE name_raw = :name AND ror_id = ''")


async def retry_unmatched(conn: Any, limit: Optional[int] = None, lookup=ror_matches,
                          pause: float = _PAUSE_SECONDS) -> Dict[str, int]:
    """Ask ROR again for the names stored without a match, after clean_name or pick changed.

    A name that now matches gets its rows instead of the empty one; the others
    stay as they are.
    """
    names = [row[0] for row in await conn.execute(_UNMATCHED)]
    if limit is not None:
        names = names[:limit]
    stats = {"names": len(names), "matched": 0, "no_match": 0, "unreachable": 0}
    for name in names:
        matches = lookup(name)
        if matches is None:
            stats["unreachable"] += 1
        elif matches:
            await conn.execute(_DELETE_UNMATCHED, {"name": name})
            await store(conn, name, matches)
            stats["matched"] += 1
        else:
            stats["no_match"] += 1
        if pause:
            time.sleep(pause)
    return stats


async def import_json(conn: Any, cache: Dict[str, Sequence[Dict[str, Any]]]) -> Dict[str, int]:
    """Store matches saved as {name: [chosen ROR item, ...]} by an earlier run."""
    stats = {"names": 0, "rows": 0}
    for name, matches in cache.items():
        stats["names"] += 1
        stats["rows"] += await store(conn, name, matches)
    return stats


if __name__ == "__main__":  # pragma: no cover
    import asyncio
    import sys

    async def _main() -> int:
        from db.db import engine
        async with engine.begin() as conn:
            if "--from-json" in sys.argv:
                path = sys.argv[sys.argv.index("--from-json") + 1]
                with open(path, encoding="utf-8") as handle:
                    print(await import_json(conn, json.load(handle)))
            elif "--retry-unmatched" in sys.argv:
                print(await retry_unmatched(conn))
            else:
                print(await match_new(conn))
        return 0

    logging.basicConfig(level=logging.INFO)
    sys.exit(asyncio.run(_main()))
