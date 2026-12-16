"""Site names matched to places through the local copy of ROR
(remote/ror_registry.py, remote/site_places.py)."""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

from vocabulary.lookup.institution_index import normalize

from tests.postgres import fresh_schema, needs_postgres, run_statements

_CRAWLER = Path(__file__).resolve().parents[3] / "ingest" / "openneuro-crawler"
if str(_CRAWLER) not in sys.path:
    sys.path.insert(0, str(_CRAWLER))

from remote import ror_registry, site_places  # noqa: E402

_L = "locations.geonames_details."
_HEADER = ["id", "status", "names.types.ror_display", "names.types.label", "names.types.alias",
           "names.types.acronym", _L + "name", _L + "country_subdivision_name", _L + "country_name",
           _L + "country_code", _L + "lat", _L + "lng"]
# A few organisations as ROR's CSV dump writes them.
_CSV = [
    ["https://ror.org/03a1kwz48", "active", "University of Tübingen", "de: Eberhard Karls Universität Tübingen",
     "", "", "Tübingen", "Baden-Wurttemberg", "Germany", "DE", "48.52", "9.05"],
    ["https://ror.org/01pxwe438", "active", "McGill University", "en: McGill University", "", "",
     "Montreal", "Quebec", "Canada", "CA", "45.5", "-73.6"],
    ["https://ror.org/04xeg9z08", "active", "National Institute of Mental Health", "", "", "en: NIMH",
     "Bethesda", "Maryland", "United States", "US", "38.98", "-77.1"],
    ["https://ror.org/05xj56w78", "active", "National Institute of Mental Health", "", "", "",
     "Klecany", "Central Bohemia", "Czechia", "CZ", "50.17", "14.41"],
    ["https://ror.org/02crff812", "active", "University of Zurich", "de: Universität Zürich", "", "en: UZH",
     "Zurich", "Zurich", "Switzerland", "CH", "47.37", "8.55"],
    ["https://ror.org/01aaaaaa1", "active", "Saint Mary Hospital", "", "", "", "London", "England",
     "United Kingdom", "GB", "51.5", "-0.17"],
    ["https://ror.org/01bbbbbb2", "active", "Saint Mary Hospital", "", "", "", "Rochester", "Minnesota",
     "United States", "US", "44.0", "-92.5"],
    # ROR lists the code 'USC' as an alias, not an acronym.
    ["https://ror.org/016gb9e15", "active", "University of the Sunshine Coast", "", "en: USC", "",
     "Sippy Downs", "Queensland", "Australia", "AU", "-26.7", "153.06"],
    ["https://ror.org/00hx57361", "active", "Princeton University", "", "", "",
     "Princeton", "New Jersey", "United States", "US", "40.35", "-74.65"],
    ["https://ror.org/000000000", "inactive", "Closed Institute", "", "", "", "Nowhere", "", "", "", "", ""],
]


def _lines():
    quote = lambda v: '"' + v.replace('"', '""') + '"'  # noqa: E731
    return [",".join(map(quote, row)) + "\n" for row in [_HEADER, *_CSV]]


def test_every_name_of_an_active_organisation_becomes_a_row() -> None:
    rows = list(ror_registry.name_rows(_lines(), "v-test"))
    assert {r["ror_id"] for r in rows} == {row[0] for row in _CSV if row[1] == "active"}
    tubingen = [r for r in rows if r["ror_id"].endswith("03a1kwz48")]
    # The language prefix of a label goes; each key once per kind.
    assert {r["key"] for r in tubingen} == {"university of tubingen", "eberhard karls universitat tubingen"}
    assert tubingen[0]["city"] == "Tübingen" and tubingen[0]["lat"] == 48.52
    assert {(r["key"], r["kind"]) for r in rows if r["ror_id"].endswith("04xeg9z08")} == {
        ("national institute of mental health", "name"), ("nimh", "acronym")}


def test_a_site_name_is_looked_up_whole_then_by_parts_of_two_words() -> None:
    assert site_places.name_keys("Department of Neurosurgery, University Hospital Zurich, Switzerland") == [
        "department of neurosurgery university hospital zurich switzerland",
        "department of neurosurgery", "university hospital zurich"]


def test_scan_file_noise_is_removed() -> None:
    clean = site_places.clean_name
    assert clean("Beijing_Normal_Universtiy_0C7E54") == "Beijing Normal Universtiy"
    assert clean("Beijing Normal Universtiy/2773C4/") == "Beijing Normal Universtiy"
    assert clean("UVN 3.0T 750W") == "UVN"
    assert clean("NIH_7T_Research") == "NIH Research"
    assert clean("Macquarie “University") == "Macquarie University"
    assert clean("Freie UniversitÃ¤t Berlin") == "Freie Universität Berlin"
    assert clean("Freie_Universitaet") == "Freie Universität"
    assert clean("Hospital_Univ._of_Pennsylvania") == "Hospital University of Pennsylvania"
    assert clean("univ tuebingen") == "university tübingen"
    # A word that only starts like an abbreviation stays.
    assert clean("Universe Institute") == "Universe Institute"
    for placeholder in ("anon", "deleted_by_bidsonym", "Research", "1234", "  "):
        assert clean(placeholder) == ""


def test_the_cleaned_name_is_looked_up_after_the_stored_one() -> None:
    assert site_places.name_keys("Washington Univ.") == [normalize("Washington Univ."),
                                                         normalize("Washington University")]
    assert site_places.name_keys("Beijing_Normal_Universtiy_0C7E54")[-1] == normalize("Beijing Normal Universtiy")
    assert site_places.name_keys("anon") == []


def test_an_old_match_is_kept_only_when_it_names_the_same_place() -> None:
    assert site_places.shares_a_word("University of Oldenburg", "Carl von Ossietzky Universität Oldenburg")
    assert site_places.shares_a_word("Hospital_Univ._of_Pennsylvania", "University of Pennsylvania")
    assert not site_places.shares_a_word("UCSB Brain Imaging Center", "Imaging Center")
    assert not site_places.shares_a_word("Nortwestern_University", "Eastern University")
    assert not site_places.shares_a_word("Paul Sabatier University", "RK University")
    # A word many places share does not confirm a match.
    assert not site_places.shares_a_word("Royal Holloway University", "Royal Ottawa Mental Health Centre")


def test_every_alias_names_a_ror_id_and_no_spelling_twice() -> None:
    import yaml
    entries = yaml.safe_load(site_places.ALIASES_PATH.read_text())
    assert all(re.fullmatch(r"https://ror\.org/0[a-z0-9]{8}", e["ror"]) and e["why"] for e in entries.values())
    assert len({normalize(name) for name in entries}) == len(entries) == len(site_places.aliases())


_TABLES = """
CREATE TABLE bids_dataset_sites (dataset_id INT, name_raw TEXT, source TEXT, ror_id TEXT);
CREATE TABLE bids_site_places (name_raw TEXT, ror_id TEXT, institution TEXT, city TEXT, region TEXT,
    country TEXT, country_code TEXT, lat DOUBLE PRECISION, lng DOUBLE PRECISION,
    matched_at TIMESTAMPTZ DEFAULT now(), PRIMARY KEY (name_raw, ror_id));
CREATE TABLE bids_ror_names (key TEXT, ror_id TEXT, kind TEXT, institution TEXT, city TEXT, region TEXT,
    country TEXT, country_code TEXT, lat DOUBLE PRECISION, lng DOUBLE PRECISION, release TEXT)
"""


@needs_postgres
def test_names_are_matched_locally_and_old_matches_kept_or_corrected() -> None:
    sites = {
        "University of Tuebingen, Germany": "",   # a part names one organisation
        "Mc Gill University": "",                 # split prefix
        "NIH_FMRIF": "",                          # site_aliases.yaml
        "Saint Mary Hospital": "",               # two organisations: kept as it was
        "NIMH": "",                               # site_aliases.yaml
        "UZH": "",                                # an acronym alone is not matched
        "USC": "",                                # a short code is not matched, even as an alias
        "UCSB Brain Imaging Center": "",          # old online match shares no word: dropped
        "Princeton_University_-_Neuroscience_Institute": "",  # a ' - ' part names one organisation
        "Paper affiliation": "https://ror.org/02crff812",  # carries its ROR id
    }
    old = [("Saint Mary Hospital", "https://ror.org/01aaaaaa1", "Saint Mary Hospital", "London"),
           ("Mc Gill University", "https://ror.org/03rmrcq20", "UBC MRI Research Centre", "Vancouver"),
           ("UCSB Brain Imaging Center", "https://ror.org/01ccccccc", "Imaging Center", "Somewhere"),
           ("Princeton_University_-_Neuroscience_Institute", "https://ror.org/01ddddddd",
            "Neuroscience Institute", "Elsewhere")]

    async def run():
        async with fresh_schema("places") as engine:
            async with engine.begin() as conn:
                await run_statements(conn, _TABLES)
                from sqlalchemy import text
                await conn.execute(text("INSERT INTO bids_dataset_sites VALUES (1, :n, 'dicom', :r)"),
                                   [{"n": n, "r": r} for n, r in sites.items()])
                await conn.execute(text("INSERT INTO bids_site_places (name_raw, ror_id, institution, city) "
                                        "VALUES (:n, :r, :i, :c)"),
                                   [{"n": n, "r": r, "i": i, "c": c} for n, r, i, c in old])
                assert await site_places.match_all(conn) == {"skipped": 1}   # no registry yet
                await ror_registry.load(conn, ror_registry.name_rows(_lines(), "v-test"))
                stats = await site_places.match_all(conn)
                rows = (await conn.execute(text("SELECT name_raw, coalesce(city, '') FROM bids_site_places"))).all()
                return stats, sorted(rows)

    stats, rows = asyncio.run(run())
    assert dict(rows) == {
        "University of Tuebingen, Germany": "Tübingen", "Mc Gill University": "Montreal",
        "NIH_FMRIF": "Bethesda", "Saint Mary Hospital": "London",
        "NIMH": "Bethesda", "UZH": "", "USC": "", "Paper affiliation": "Zurich",
        "UCSB Brain Imaging Center": "", "Princeton_University_-_Neuroscience_Institute": "Princeton"}
    assert stats == {"names": 10, "matched": 6, "kept": 1, "dropped": 1, "unmatched": 2}
