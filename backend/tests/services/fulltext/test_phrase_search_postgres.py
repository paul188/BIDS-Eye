"""A phrase query finds its words side by side in stored text, stop words
included (stored vectors keep them, migration 0007), and nowhere else.
A hyphenated word is stored as its parts (migration 0013), so a phrase
across a hyphen is found too."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.postgres import needs_postgres, rolled_back

TEXTS = {
    "adjacent": "We acquired opposite phase encoding directions for every run.",
    "hyphen": "We acquired opposite phase-encoding directions.",
    "plural": "Two phase encodings were used.",
    "reversed": "The encoding phase came before retrieval.",
    "apart": "Each phase of the memory encoding task.",
    "mind": "A theory of mind task in children.",
    "mind_apart": "A theory about the mind.",
}


@needs_postgres
@pytest.mark.parametrize("query, found", [
    ("(phase <-> encoding)", {"adjacent", "hyphen", "plural"}),
    ("(opposite <-> phase <-> encoding)", {"adjacent", "hyphen"}),
    ("(theory <-> of <-> mind)", {"mind"}),
    ("phase & encoding", {"adjacent", "hyphen", "plural", "reversed", "apart"}),
])
def test_a_phrase_matches_only_side_by_side(migrated_database: str, query: str, found) -> None:
    async def work(conn):
        rows = await conn.execute(text(
            "SELECT name FROM (VALUES " + ", ".join(f"(:n{i}, :t{i})" for i in range(len(TEXTS))) + ") AS t(name, body) "
            "WHERE to_tsvector('bidseye_english_all', body) @@ to_tsquery('bidseye_english', :q)"),
            {"q": query, **{f"n{i}": n for i, n in enumerate(TEXTS)},
             **{f"t{i}": t for i, t in enumerate(TEXTS.values())}})
        return {r[0] for r in rows}

    assert rolled_back(migrated_database, work) == found
