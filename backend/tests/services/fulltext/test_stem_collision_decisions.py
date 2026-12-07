"""Word-form decisions in the shipped lists (vocabulary/lists/stem_collisions.yaml,
vocabulary/lists/word_form_pairs.json), one case per finding.

test_stem_collisions.py checks the rules with lists of its own; this file
checks that the decisions themselves still hold. A case that fails means a
list edit changed a decision: fix the list, or change the case on purpose.
"""

from __future__ import annotations

import pytest

from vocabulary.text_search import stem_collisions


@pytest.fixture(autouse=True)
def shipped_lists():
    """Read the shipped files, not a list another test left in the cache."""
    stem_collisions._reviewed.cache_clear()
    stem_collisions._stored_pairs.cache_clear()
    yield
    stem_collisions._reviewed.cache_clear()
    stem_collisions._stored_pairs.cache_clear()


# (asked word, form it must not find, where the decision comes from)
APART = [
    ("ageing", "age", "growing old, not any mention of an age"),
    ("aging", "aged", "other spelling of the asked word"),
    ("ageings", "ages", "plural of the asked word"),
    ("severe", "several", "shared stem"),
    ("severity", "several", "other form in the same group"),
    ("weight", "weighted", "body weight, not T1-weighted"),
    ("structural", "structure", "every README names the Brain Imaging Data Structure"),
    ("function", "functional", "executive function, not functional MRI"),
    ("organ", "organised", "British spelling of an excluded form"),
    ("organs", "organization", "plural of the asked word"),
    ("localizer", "local", "localizer scan"),
    ("localiser", "localized", "British spelling of the asked word"),
    ("meaning", "mean", "semantic meaning, not the mean age"),
    ("ad", "added", "AD is Alzheimer's disease"),
    ("hand", "handed", "the hand, not right-handed participants"),
    ("internal", "international", "shared stem"),
    ("object", "objective", "objects shown, not a study's objective"),
    ("objective", "object", "listed both ways"),
    ("timing", "time", "reviewed pair in word_form_pairs.json"),
    ("timings", "times", "plural of a reviewed pair"),
    ("accessed", "accession", "accession numbers, reviewed pair"),
]

# (asked word, form it still finds, why)
TOGETHER = [
    ("age", "ageing", "a pair goes one way: a search for age may find ageing"),
    ("aged", "ageing", "pair not judged in this direction"),
    ("functional", "function", "pair not judged in this direction"),
    ("started", "start", "the model said different, the review said same"),
    ("released", "release", "the model said different, the review said same"),
    ("accessed", "access", "same word; only accession is apart"),
    ("depression", "depressive", "listed as stemmed"),
]


@pytest.mark.parametrize("asked,other,why", APART, ids=[f"{a}-{b}" for a, b, _ in APART])
def test_a_search_does_not_find_a_form_judged_different(asked, other, why) -> None:
    assert other in stem_collisions.excluded_forms(asked), why


@pytest.mark.parametrize("asked,other,why", TOGETHER, ids=[f"{a}-{b}" for a, b, _ in TOGETHER])
def test_a_search_still_finds_a_form_judged_the_same(asked, other, why) -> None:
    assert other not in stem_collisions.excluded_forms(asked), why
