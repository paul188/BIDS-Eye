from __future__ import annotations

import os

import pytest

from tests import postgres


def pytest_sessionstart(session: pytest.Session) -> None:
    """In CI the database tests must run: there a missing BIDSEYE_TEST_PG_DSN
    is an error, not a reason to skip them unnoticed."""
    if os.getenv("CI") and not postgres.DSN:
        raise pytest.UsageError(f"{postgres.DSN_VARIABLE} is not set, so the database tests would be skipped")


@pytest.fixture
def empty_database():
    """The URL of a new database without tables (tests/postgres.py)."""
    with postgres.new_database("empty") as url:
        yield url


@pytest.fixture(scope="session")
def migrated_database():
    """The URL of a database the Alembic revisions built (backend/migrations/).
    One for the whole run: a test changes nothing in it, or rolls back."""
    from alembic import command

    from services.schema.revision import alembic_config

    with postgres.new_database("migrated") as url:
        command.upgrade(alembic_config(url), "head")
        yield url


@pytest.fixture(autouse=True)
def _no_listed_phrases(monkeypatch):
    """Tests run without the generated lists/phrase_terms.yaml, so a new phrase
    there changes no test of another search. tests/vocabulary/test_phrase_terms.py
    sets its own phrases."""
    from vocabulary.text_search import phrase_terms

    monkeypatch.setattr(phrase_terms, "listed", lambda: frozenset())
    monkeypatch.setattr(phrase_terms, "longest", lambda: 0)
    monkeypatch.setattr(phrase_terms, "closed", lambda: frozenset())


@pytest.fixture(autouse=True)
def _fresh_rate_limits():
    """Every test starts with empty rate-limit counts (security/rate_limits.py keeps them
    in memory for the whole process)."""
    from security import rate_limits

    rate_limits.reset()
    yield
    rate_limits.reset()


@pytest.fixture(autouse=True)
def _empty_database_stats(monkeypatch):
    """Every test starts with empty database_stats, freshly loaded: no usable
    optional column, no coded values, no names. A test may assign its
    own parts (database_stats.coverage = full_coverage([...]), tests/helpers.py); they are
    put back afterwards. Preprocessing answers its DB back-check from
    database_stats.values, so values left by one test would change the next."""
    import time

    from services.database_stats.database_stats import ColumnCoverage, InstitutionAndPlaceNames, ValueCounts, database_stats

    monkeypatch.setattr(database_stats, "coverage", ColumnCoverage())
    monkeypatch.setattr(database_stats, "values", ValueCounts())
    monkeypatch.setattr(database_stats, "institutions_and_places", InstitutionAndPlaceNames())
    # As after startup: a search does not reload before REFRESH_SECONDS.
    monkeypatch.setattr(database_stats, "_last_attempt", time.monotonic())
