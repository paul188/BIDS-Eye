"""Every search request gets one anonymous query_log row, written by the
request middleware once the answer is sent (request_log.after_response,
services/stores/query_log.py): an answered search, a failed one, and each
request of a double submit. The row carries the request's ID, so it leads to
the request's log lines.

A search's query_log row never says who asked, and for a user who has not
turned on "Remember my searches and search results" it is the only record
(the saved searches are services/stores/search_history.py, checked in
tests/test_search_history.py). The site's privacy notice says so
(frontend/src/components/CookieBanner.vue).
Until November 2026 a second table, user_queries, kept each question with the
asker's GitHub login; it was removed for that notice.

Needs the BIDS-SQL submodule (routers.search imports the db package)."""

import asyncio

import httpx
import pytest
from fastapi import FastAPI

from observability import request_log
import routers.search as query_router
from routers.deps import get_db, github_id, require_auth
from exceptions.handlers import add_error_handlers
from routers.schemas import TextToSQLResult
from security import rate_limits
from services import query_guard
from search_pipeline.retrieve import search, search_runner
from services.stores import query_log


class _Session:
    """A session of query_log's own: keeps what it committed."""

    committed: list = []

    def __init__(self) -> None:
        self.added: list = []

    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    def add(self, row) -> None:
        self.added.append(row)

    async def commit(self) -> None:
        _Session.committed.extend(self.added)


@pytest.fixture
def rows(monkeypatch) -> list:
    """The query_log rows committed during the test."""
    committed: list = []
    monkeypatch.setattr(_Session, "committed", committed)
    monkeypatch.setattr(query_log, "_new_session", _Session)
    return committed


@pytest.fixture(autouse=True)
def _fresh_limits():
    rate_limits.reset()
    yield
    rate_limits.reset()


def _app(account: int | None = None) -> FastAPI:
    app = FastAPI()
    add_error_handlers(app)
    app.add_middleware(request_log.RequestIdMiddleware)
    app.include_router(query_router.search_router, prefix="/api")

    async def no_db():
        yield None

    app.dependency_overrides[get_db] = no_db
    app.dependency_overrides[require_auth] = lambda: {"sub": "a"}
    app.dependency_overrides[github_id] = lambda: account
    return app


def _translates(monkeypatch, total: int = 0) -> list[str]:
    """A real search with the translation and the page stubbed; counts runs."""
    runs: list[str] = []

    async def translate(question: str) -> TextToSQLResult:
        runs.append(question)
        await asyncio.sleep(0.05)
        return TextToSQLResult(sql="SELECT 1", explanation="")

    async def page(*args, **kwargs):
        return [], total

    monkeypatch.setattr(search, "text_to_sql", translate)
    monkeypatch.setattr(search_runner, "run_page", page)
    return runs


async def _post_all(app: FastAPI, *questions: str) -> list[httpx.Response]:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await asyncio.gather(*(client.post("/api/query", json={"question": q})
                                      for q in questions))


def _post(app: FastAPI, question: str = "fMRI datasets with n-back") -> httpx.Response:
    return asyncio.run(_post_all(app, question))[0]


def test_an_answered_search_is_logged_with_its_request(monkeypatch, rows) -> None:
    _translates(monkeypatch, total=7)
    reply = _post(_app())

    assert reply.status_code == 200
    (row,) = rows
    assert (row.question, row.total, row.from_cache, row.shared, row.error, row.status) == (
        "fMRI datasets with n-back", 7, False, False, None, 200)
    assert row.payload and '"sql": "SELECT 1"' in row.payload
    # The ID on the request's log lines and in its answer's header.
    assert row.request_id == reply.headers[request_log.HEADER]
    assert row.duration_ms >= 50 and row.asked_at.tzinfo is not None


@pytest.mark.parametrize("error, status", [
    (query_guard.SearchBusyError("no search slot free within 30s"), 503),
    (RuntimeError("password=hunter2 in the connection string"), 500),
])
def test_a_failed_search_is_logged_with_its_error_class(monkeypatch, rows, error, status) -> None:
    async def fails(session, question):
        raise error

    monkeypatch.setattr(search, "answer_question", fails)
    reply = _post(_app())

    assert reply.status_code == status
    (row,) = rows
    assert (row.question, row.payload, row.total, row.error, row.status) == (
        "fMRI datasets with n-back", None, None, type(error).__name__, status)
    assert row.request_id == reply.headers[request_log.HEADER]
    # The class only: the message may hold anything.
    assert "hunter2" not in str(vars(row))


def test_each_request_of_a_shared_search_has_its_row(monkeypatch, rows) -> None:
    runs = _translates(monkeypatch)
    first, second = asyncio.run(_post_all(_app(), "drawings or art", "Drawings or art?"))

    assert len(runs) == 1                         # one search, started by either request
    assert sorted(r.shared for r in rows) == [False, True]
    (ran,) = [r for r in rows if not r.shared]
    assert ran.question == runs[0]
    assert {r.request_id for r in rows} == {first.headers[request_log.HEADER],
                                            second.headers[request_log.HEADER]}
    assert {r.question for r in rows} == {"drawings or art", "Drawings or art?"}


def test_a_request_the_rate_limit_refuses_has_no_row(monkeypatch, rows) -> None:
    _translates(monkeypatch)

    async def refused():
        raise rate_limits.RateLimitError("search per day used up")

    app = _app()
    (route,) = [r for r in app.routes if getattr(r, "path", "") == "/api/query"
                and "POST" in r.methods]
    app.dependency_overrides[route.dependencies[0].dependency] = refused
    assert _post(app).status_code == 429
    assert rows == []


def test_no_row_records_who_asked(monkeypatch, rows) -> None:
    # The route gets the GitHub account number (GithubIdDep), never the login.
    # With history on it goes into the history entry only (stubbed here).
    saved: list = []

    async def record(session_, account, question, response):
        saved.append(account)
        return None

    monkeypatch.setattr(query_router.search_history, "record", record)
    _translates(monkeypatch)
    assert _post(_app(account=4242)).status_code == 200

    assert saved == [4242]
    (row,) = rows
    assert "4242" not in {str(value) for value in vars(row).values()}, row
