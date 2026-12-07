"""README words for an asked age range (services/uncertain/fields/age/patterns.py).

Children span 0-18 (lists/age_groups.yaml); their adolescent and infant
words still say nothing about a range inside another group.
"""
from __future__ import annotations

from services.uncertain.fields.age.patterns import age_group_words


def test_a_range_inside_a_covered_group_gets_only_that_group() -> None:
    assert "children" not in age_group_words(0, 2) and "infants" in age_group_words(0, 2)
    assert "children" not in age_group_words(13, 17) and "teenagers" in age_group_words(13, 17)


def test_children_add_only_their_own_words() -> None:
    words = age_group_words(5, 10)
    assert "children" in words and "teenagers" not in words and "infants" not in words


def test_a_wide_range_gets_every_group_it_spans() -> None:
    words = age_group_words(0, 17)
    assert {"infants", "children", "teenagers"} <= set(words)
    assert "elderly" in age_group_words(18, 100)
