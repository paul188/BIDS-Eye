"""One folding for question and stored text (backend/vocabulary/text_search/text_fold.py).

The PostgreSQL test checks that every word of a folded question is a word
the stored vectors hold for the same text (configuration of migration 0006),
so the two sides meet word for word.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest
from vocabulary.text_search.text_fold import fold

from services.fulltext.vectors import EXACT_TS_CONFIG
from tests.postgres import fresh_schema, needs_postgres


@pytest.mark.parametrize("raw, folded", [
    ("Sjögren’s Syndrome", "sjogren syndrome"),
    ("Guillain-Barré", "guillain-barre"),
    ("O'Neill", "o neill"),
    ("patients' data", "patients data"),
    ("Straße", "strasse"),
    ("Bjørn", "bjorn"),
    ("ﬁbre", "fibre"),
    ("T1-weighted", "t1-weighted"),
])
def test_fold(raw, folded):
    assert fold(raw) == folded


_TEXTS = ["O'Neill", "Parkinson's disease", "patients' data", "Go/No-Go task", "T1-weighted MP2RAGE",
          "resting-state fMRI", "Sjögren syndrome", "Ménière's disease", "Straße", "naïve", "ﬁbre", "Bjørn"]


@needs_postgres
@pytest.mark.parametrize("text", _TEXTS)
def test_question_words_are_stored_words(text):
    async def stored() -> set:
        from sqlalchemy import text as sql
        async with fresh_schema("fold") as engine, engine.connect() as conn:
            # As the stored vectors are built (openneuro_metadata.py): '/' read as a space.
            rows = await conn.execute(sql(
                f"SELECT tsvector_to_array(to_tsvector('{EXACT_TS_CONFIG}', translate(:t, '/', ' ')))"),
                {"t": text})
            return set(rows.scalar_one())

    assert set(re.findall(r"[^\W_]+", fold(text))) <= asyncio.run(stored())


# The text that must stay exact: a stored question's key, ids made from names.
_MAY_FOLD_ITSELF = {"text_fold.py", "saved_sql.py", "build_reference_vocabulary.py"}


def test_no_other_folding():
    backend = Path(__file__).resolve().parents[2]
    copies = [str(path.relative_to(backend)) for path in backend.rglob("*.py")
              if "tests" not in path.parts and path.name not in _MAY_FOLD_ITSELF
              and re.search(r"unicodedata\.(normalize|combining)\(", path.read_text(encoding="utf-8"))]
    assert not copies, f"fold text with text_fold.fold, not on its own: {copies}"
