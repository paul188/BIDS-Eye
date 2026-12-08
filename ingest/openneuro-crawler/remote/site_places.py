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
  2. a scanner-site code listed in backend/vocabulary/lists/site_aliases.yaml
     (hand-checked: 'NIH_FMRIF', 'SC3T', 'Hertie-Institut');
  3. a name of exactly one organisation: the whole site name, else one of its
     comma- or semicolon-separated parts of two words or more
     ('Department of Neurosurgery, University Hospital Zurich'). Each is
     tried as stored, then cleaned of what scanners add (clean_name:
     'Beijing_Normal_Universtiy_0C7E54', 'Freie UniversitÃ¤t Berlin',
     'Hospital_Univ._of_Pennsylvania'). A placeholder ('anon',
     'deleted_by_bidsonym') matches nothing.

Acronyms are not matched by themselves: ROR shares most of them, and even
unique ones went wrong ('CISC' was a steel institute, 'ECAT' an
environmental centre). ROR also lists short codes as aliases, so a one-word
name shorter than _MIN_ONE_WORD letters is matched only through
site_aliases.yaml: 'USC' is an alias of the University of the Sunshine Coast,
while the scanner sites that say USC are in Los Angeles. 'UGent' and
'Caltech' still match. A name no rule matches keeps the rows ROR's online matching gave it
(until 2026-11-30) only where the ROR name shares a word that says which
place it is (shares_a_word): 'University of Oldenburg' keeps Carl von
Ossietzky Universität Oldenburg, 'UCSB Brain Imaging Center' loses the
generic 'Imaging Center' and 'Nortwestern_University' loses Eastern
University. A name left without a match gets one row with ror_id ''.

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

import yaml
from vocabulary.lookup.institution_index import distinctive_tokens, normalize
from vocabulary.vocabulary_lists import LISTS_DIR
from sqlalchemy import text

log = logging.getLogger(__name__)

ALIASES_PATH = LISTS_DIR / "site_aliases.yaml"
# One-word names shorter than this go through site_aliases.yaml only.
_MIN_ONE_WORD = 5
_PLACE_COLUMNS = ("institution", "city", "region", "country", "country_code", "lat", "lng")

_ALL_NAMES = text("SELECT name_raw, max(coalesce(ror_id, '')) FROM bids_dataset_sites "
                  "GROUP BY name_raw ORDER BY 1")
_REGISTRY_LOADED = text("SELECT EXISTS (SELECT 1 FROM bids_ror_names)")
_BY_KEY = text("SELECT DISTINCT ror_id FROM bids_ror_names WHERE key = :key AND kind = 'name'")
_PLACE = text(f"SELECT {', '.join(_PLACE_COLUMNS)} FROM bids_ror_names WHERE ror_id = :ror_id LIMIT 1")
_ROWS = text("SELECT ror_id, coalesce(institution, '') FROM bids_site_places WHERE name_raw = :name")
_DELETE_ONE = text("DELETE FROM bids_site_places WHERE name_raw = :name AND ror_id = :ror_id")
_DELETE = text("DELETE FROM bids_site_places WHERE name_raw = :name")
_INSERT = text(
    "INSERT INTO bids_site_places (name_raw, ror_id, institution, city, region, country, "
    "country_code, lat, lng) VALUES (:name_raw, :ror_id, :institution, :city, :region, "
    ":country, :country_code, :lat, :lng)")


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
    return text[:500]


def aliases(path: Path = ALIASES_PATH) -> Dict[str, str]:
    """normalize(site name) → ROR id, from site_aliases.yaml."""
    return {normalize(name): entry["ror"] for name, entry in yaml.safe_load(path.read_text()).items()}


def name_keys(name: str) -> List[str]:
    """The keys a site name is looked up by: the whole name, then each part of two
    words or more (split at ',', ';' and ' - '); each first as stored, then
    cleaned (clean_name). None for a placeholder."""
    cleaned = clean_name(name)
    if not cleaned:
        return []
    keys: List[str] = []
    for text_ in dict.fromkeys((name, cleaned)):
        whole = normalize(text_)
        parts = [normalize(part) for part in re.split(r"[,;]|\s-\s", text_)]
        keys += [whole] + [part for part in parts if " " in part]
    return [key for key in dict.fromkeys(keys) if key]


async def ror_id_for(conn: Any, name: str, given: str, known: Mapping[str, str]) -> Optional[str]:
    """The ROR id *name* is matched to (rules 1-3 above), or None."""
    if given:
        return given
    keys = name_keys(name)
    for key in keys:
        if key in known:
            return known[key]
    for key in keys:
        if " " not in key and len(key) < _MIN_ONE_WORD:
            continue
        ids = (await conn.execute(_BY_KEY, {"key": key})).scalars().all()
        if len(ids) == 1:
            return ids[0]
    return None


# Words that institution_index counts as distinctive but that too many places
# share to confirm an old match: 'Royal Holloway University' is not the Royal
# Ottawa Mental Health Centre.
_WEAK_WORDS = frozenset({"royal", "general", "western", "eastern", "northern", "southern",
                         "central", "cancer", "mental", "children", "childrens"})


def shares_a_word(name: str, institution: str) -> bool:
    """True when the ROR *institution* and the site *name* share a word that says
    which place it is (institution_index.distinctive_tokens). 'University of
    Oldenburg' and 'Carl von Ossietzky Universität Oldenburg' do;
    'UCSB Brain Imaging Center' and 'Imaging Center' do not."""
    words = set(distinctive_tokens(name)) | set(distinctive_tokens(clean_name(name)))
    return bool((words & set(distinctive_tokens(institution))) - _WEAK_WORDS)


async def match_all(conn: Any) -> Dict[str, int]:
    """Match every site name again; see the module docstring."""
    if not (await conn.execute(_REGISTRY_LOADED)).scalar():
        log.warning("bids_ror_names is empty: load a ROR release first (python -m remote.ror_registry)")
        return {"skipped": 1}
    known = aliases()
    stats = {"names": 0, "matched": 0, "kept": 0, "dropped": 0, "unmatched": 0}
    for name, given in (await conn.execute(_ALL_NAMES)).all():
        stats["names"] += 1
        ror_id = await ror_id_for(conn, name, given, known)
        place = (await conn.execute(_PLACE, {"ror_id": ror_id})).first() if ror_id else None
        if place:
            await conn.execute(_DELETE, {"name": name})
            await conn.execute(_INSERT, {"name_raw": name, "ror_id": ror_id,
                                         **dict(zip(_PLACE_COLUMNS, place))})
            stats["matched"] += 1
            continue
        rows = (await conn.execute(_ROWS, {"name": name})).all()
        old = [(old_id, institution) for old_id, institution in rows if old_id]
        good = [old_id for old_id, institution in old if shares_a_word(name, institution)]
        for old_id, _ in old:
            if old_id not in good:
                await conn.execute(_DELETE_ONE, {"name": name, "ror_id": old_id})
        if good:
            stats["kept"] += 1
            continue
        if old or not rows:
            await conn.execute(_INSERT, {"name_raw": name, "ror_id": "",
                                         **dict.fromkeys(_PLACE_COLUMNS)})
        stats["dropped" if old else "unmatched"] += 1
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
