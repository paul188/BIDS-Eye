"""The synonym file PostgreSQL reads (deploy/postgres/bidseye_irregular.syn)
says what backend/vocabulary/text_search/irregular_forms.py says.

The stems come from PostgreSQL's English stemmer, so that check needs the
scratch Postgres (tests/postgres.py); it prints the file to write when the
list changed.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from sqlalchemy import text

from vocabulary.text_search import irregular_forms
from vocabulary.text_search.irregular_forms import FORMS, LEFT_OUT

from tests.postgres import needs_postgres, scratch_engine

SYNONYM_FILE = Path(__file__).resolve().parents[3] / "deploy" / "postgres" / "bidseye_irregular.syn"


def test_the_file_lists_the_forms_in_order() -> None:
    lines = SYNONYM_FILE.read_text().splitlines()
    assert [line.split()[0] for line in lines] == list(FORMS)


def test_every_line_is_a_form_and_a_stem() -> None:
    # A synonym file has no comments: a '#' line would map the word '#'.
    for line in SYNONYM_FILE.read_text().splitlines():
        assert re.fullmatch(r"[a-z]+ [a-z]+", line), line


def test_no_form_is_both_listed_and_left_out() -> None:
    assert not set(FORMS) & set(LEFT_OUT)
    assert all(form == form.lower() for form in FORMS)


async def _stems(words: list[str]) -> list[list[str] | None]:
    """english_stem of each word: one lexeme, [] for a stop word."""
    async with scratch_engine() as engine, engine.connect() as conn:
        return list((await conn.execute(
            text("SELECT ts_lexize('english_stem', w) FROM unnest(CAST(:words AS text[])) AS w"),
            {"words": words})).scalars())


@needs_postgres
def test_the_file_maps_each_form_to_the_stem_of_its_base_word() -> None:
    bases = sorted(set(FORMS.values()))
    stems = dict(zip(bases, asyncio.run(_stems(bases)), strict=True))
    assert all(len(stem) == 1 for stem in stems.values()), stems
    expected = irregular_forms.synonym_file_text({base: stem[0] for base, stem in stems.items()})
    assert SYNONYM_FILE.read_text() == expected, f"write {SYNONYM_FILE}:\n{expected}"


@needs_postgres
def test_each_form_needs_the_dictionary() -> None:
    """A form the stemmer already joins with its base word ("vertebrae") or
    drops as a stop word does not belong in the list."""
    forms = list(FORMS)
    form_stems = asyncio.run(_stems(forms))
    base_stems = asyncio.run(_stems([FORMS[form] for form in forms]))
    joined = [form for form, own, base in zip(forms, form_stems, base_stems, strict=True) if own == base]
    stop_words = [form for form, own in zip(forms, form_stems, strict=True) if own == []]
    assert joined == [] and stop_words == []
