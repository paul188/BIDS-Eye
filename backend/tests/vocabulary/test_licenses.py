"""The license a card shows for what the uploader wrote (vocabulary/concepts/licenses.py).
The texts are the ones in the catalogue on 2026-12-16."""

from __future__ import annotations

import pytest

from vocabulary.concepts.licenses import license_of

_PDDL_PARAGRAPH = (
    "This dataset is made available under the Public Domain Dedication and License \nv1.0, whose full text "
    "can be found at \nhttp://www.opendatacommons.org/licenses/pddl/1.0/. \nWe hope that all users will follow "
    "the ODC Attribution/Share-Alike \nCommunity Norms (http://www.opendatacommons.org/norms/odc-by-sa/).")


@pytest.mark.parametrize(("written", "label"), [
    ("CC0", "CC0"),
    ("CCO", "CC0"),
    ("CCo", "CC0"),
    ("Creative Commons CC0 1.0", "CC0"),
    ("This dataset is made available under the CC0 License.", "CC0"),
    ("PDDL", "PDDL"),
    ("PPDL", "PDDL"),
    ("PDDL (http://opendatacommons.org/licenses/pddl/)", "PDDL"),
    (_PDDL_PARAGRAPH, "PDDL"),
    ("PD", "Public domain"),
    ("CC BY", "CC BY"),
    ("CC-BY 4.0", "CC BY 4.0"),
    ("CC-By Attribution 4.0 International", "CC BY 4.0"),
    ("Creative Commons Attribution 4.0 International (CC-BY 4.0)", "CC BY 4.0"),
    ("Creative Commons Attribution 4.0 International Public License", "CC BY 4.0"),
    ("CC-BY-SA", "CC BY-SA"),
    ("CC-BY-SA 4.0", "CC BY-SA 4.0"),
    ("This data is made available under the Creative Commons BY-SA 4.0 International License.", "CC BY-SA 4.0"),
    ("These data are made available under the Creative Commons BY-SA 4.0 International License.", "CC BY-SA 4.0"),
    ("CC BY-NC 4.0i", "CC BY-NC 4.0"),
    ("Creative Commons Attribution-NonCommercial 4.0 International", "CC BY-NC 4.0"),
    ("https://creativecommons.org/licenses/by-nc-sa/4.0/", "CC BY-NC-SA 4.0"),
    (None, "not stated"),
    (" \n", "not stated"),
    ("Not Specified", "not stated"),
    # Names the PDDL only as an example.
    ("TODO: choose a license, e.g. PDDL (http://opendatacommons.org/licenses/pddl/)", "not stated"),
    ("Creative commons", "other terms"),
    ("Pleaes refer to README", "other terms"),
    ("NA - not for public distribution (yet)", "other terms"),
])
def test_what_uploaders_wrote(written: str | None, label: str) -> None:
    assert license_of(written).label == label


def test_unlisted_text_is_quoted() -> None:
    found = license_of("NA - not for\npublic distribution (yet)")
    assert found.meaning.endswith("“NA - not for public distribution (yet)”")
    assert found.url is None
    assert len(license_of("word " * 500).meaning) < 400


def test_a_version_that_is_not_listed_is_not_guessed() -> None:
    assert license_of("CC BY 3.0").label == "other terms"
    assert license_of("https://creativecommons.org/licenses/by/3.0/").label == "other terms"


def test_two_licenses_are_not_one() -> None:
    both = "https://creativecommons.org/licenses/by/4.0/ or https://creativecommons.org/licenses/by-nc/4.0/"
    assert license_of(both).label == "other terms"
