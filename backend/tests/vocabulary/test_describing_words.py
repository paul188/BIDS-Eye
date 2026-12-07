"""Describing words ("in humans", "in vivo") are no search words (describing_words.py).

Live 2026-12-03: "spinal cord in humans" required the word "human"
(7 of 31 spinal cord datasets); "Cervical cord MRI in-vivo human" required "in vivo"
(1 of 24).
"""
from __future__ import annotations

import pytest

from vocabulary.words.describing_words import Stripped, strip_describing


@pytest.mark.parametrize("term, text, human", [
    ("spine in humans", "spine", True),
    ("human spine", "spine", True),
    ("Cervical cord MRI in-vivo human", "Cervical cord MRI", True),
    ("spinal cord in in-vivo humans", "spinal cord", True),
    ("spinal cord in alive humans", "spinal cord", True),
    ("spinal cord MRI in vivo", "spinal cord MRI", False),
    ("MRI of human spine", "MRI of spine", True),
    ("in vivo", "", False),
    ("humans", "", True),
])
def test_describing_words_go(term: str, text: str, human: bool) -> None:
    out = strip_describing(term)
    assert (out.text, out.human) == (text, human)
    assert out.changed


@pytest.mark.parametrize("term", ["event-related potentials", "spinal cord", "living alone",
                                  "humanities", "ex vivo", "vivid imagery", ""])
def test_other_terms_stay(term: str) -> None:
    assert strip_describing(term) == Stripped(term)
