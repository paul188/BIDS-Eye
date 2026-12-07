from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_CRAWLER = ROOT / "ingest" / "openneuro-crawler"
if str(_CRAWLER) not in sys.path:
    sys.path.insert(0, str(_CRAWLER))

from remote import site_places  # noqa: E402
from remote.site_places import clean_name, pick  # noqa: E402


def _item(ror_id: str, *names: tuple[str, str], chosen: bool = False) -> dict:
    return {"chosen": chosen, "organization": {
        "id": ror_id, "names": [{"value": value, "types": [kind]} for value, kind in names]}}


def test_scan_file_noise_is_removed() -> None:
    assert clean_name("Beijing_Normal_Universtiy_0C7E54") == "Beijing Normal Universtiy"
    assert clean_name("Beijing Normal Universtiy/2773C4/") == "Beijing Normal Universtiy"
    assert clean_name("UVN 3.0T 750W") == "UVN"
    assert clean_name("NIH_7T_Research") == "NIH Research"
    assert clean_name("Macquarie “University") == "Macquarie University"


def test_spellings_are_repaired() -> None:
    assert clean_name("Freie UniversitÃ¤t Berlin") == "Freie Universität Berlin"
    assert clean_name("Freie_Universitaet") == "Freie Universität"
    assert clean_name("Hospital_Univ._of_Pennsylvania") == "Hospital University of Pennsylvania"
    assert clean_name("univ tuebingen") == "university tübingen"
    # A word that only starts like an abbreviation stays.
    assert clean_name("Universe Institute") == "Universe Institute"


def test_placeholders_name_nothing() -> None:
    for name in ("anon", "deleted_by_bidsonym", "Research", "1234", "  "):
        assert clean_name(name) == ""


def test_rors_own_choice_wins() -> None:
    chosen = _item("r1", ("Freie Universität Berlin", "ror_display"), chosen=True)
    other = _item("r2", ("Technische Universität Berlin", "ror_display"))
    assert pick("Freie Universität Berlin", [chosen, other]) == [chosen]


def test_one_organisation_with_the_same_name_is_kept() -> None:
    princeton = _item("r1", ("Princeton University", "ror_display"))
    press = _item("r2", ("Princeton University Press", "ror_display"))
    assert pick("Princeton University", [princeton, press]) == [princeton]
    # Labels and aliases count, case and accents and a leading 'The' do not.
    austin = _item("r3", ("The University of Texas at Austin", "ror_display"), ("UT Austin", "alias"))
    assert pick("University of Texas at Austin", [austin]) == [austin]
    zurich = _item("r4", ("University Hospital Zurich", "ror_display"), ("Universitätsspital Zürich", "label"))
    assert pick("universitatsspital zurich", [zurich]) == [zurich]


def test_two_organisations_with_the_same_name_are_no_match() -> None:
    us = _item("r1", ("Northwestern University", "ror_display"))
    ph = _item("r2", ("Northwestern University", "ror_display"))
    assert pick("Northwestern University", [us, ph]) == []


def test_acronyms_and_near_names_are_no_match() -> None:
    mit = _item("r1", ("Massachusetts Institute of Technology", "ror_display"), ("MIT", "acronym"))
    assert pick("MIT", [mit]) == []
    wave = _item("r2", ("Wave Neuroscience", "ror_display"))
    assert pick("NIH Combined Neuroscience IRB", [wave]) == []


def test_retry_replaces_only_names_that_now_match() -> None:
    class _Conn:
        def __init__(self) -> None:
            self.calls: list[tuple[str, object]] = []

        async def execute(self, statement, params=None):
            sql = str(statement)
            self.calls.append((sql.split()[0], params))
            if sql.startswith("SELECT"):
                return [("Princeton_University",), ("SC3T",), ("Offline",)]
            return None

    found = [_item("https://ror.org/00hx57361", ("Princeton University", "ror_display"))]
    answers = {"Princeton_University": found, "SC3T": [], "Offline": None}
    conn = _Conn()
    stats = asyncio.run(site_places.retry_unmatched(conn, lookup=answers.get, pause=0))
    assert stats == {"names": 3, "matched": 1, "no_match": 1, "unreachable": 1}
    deletes = [params for verb, params in conn.calls if verb == "DELETE"]
    inserts = [params for verb, params in conn.calls if verb == "INSERT"]
    assert deletes == [{"name": "Princeton_University"}]
    assert [row["ror_id"] for row in inserts[0]] == ["https://ror.org/00hx57361"]
