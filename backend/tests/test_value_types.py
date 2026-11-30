"""The facts about a field's values (services/schema/value_types.py) and their use."""

from services.results.display.values import Age
from services.schema.value_types import AGE, Comparison
from services.sql_tree import Bounds


def test_age_facts():
    assert AGE.clamped(None, 30) == (0.0, 30) and AGE.clamped(-5, 500) == (0.0, 120.0)
    assert AGE.is_whole_range(0, 120) and not AGE.is_whole_range(18, 120)
    assert not AGE.recorded(0) and AGE.recorded(0.5)
    assert AGE.valid(30) and not AGE.valid(200)
    assert Comparison.EQUAL in AGE.comparisons and Comparison.LIKE not in AGE.comparisons


def test_an_exact_age_is_one_number():
    # "Age · 40–40" for p.age = 40 (benchmark query, 2026-11-26).
    assert Age(Bounds(low=40, high=40)).format().text == "40"
    assert Age(Bounds(low=0.5)).format().text == "6 months+"
    assert Age(Bounds(high=2, high_inclusive=False)).format().text == "under 2"
