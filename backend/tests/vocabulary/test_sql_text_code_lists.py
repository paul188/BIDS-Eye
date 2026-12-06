"""Code lists written into generated SQL (sql_text.in_list / is_one_of)."""

from __future__ import annotations

from vocabulary.conditions.sql_text import in_list, is_one_of


def test_one_code_is_an_equality():
    assert is_one_of("o2.task", ["rest"]) == "o2.task = 'rest'"


def test_several_codes_are_an_in_list():
    assert is_one_of("o2.task", ["rest", "nback"]) == "o2.task IN ('rest', 'nback')"


def test_in_list_keeps_in_for_one_code():
    assert in_list("p.diagnosis", ["ADHD"]) == "p.diagnosis IN ('ADHD')"


def test_an_apostrophe_stays_inside_the_literal():
    assert is_one_of("o2.task", ["o'clock"]) == "o2.task = 'o''clock'"
    assert in_list("o2.task", ["a", "b'c"]) == "o2.task IN ('a', 'b''c')"
