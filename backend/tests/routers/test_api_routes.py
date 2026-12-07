"""Rules every route of the real app keeps, read from main.app itself, so a
new route is checked without a test of its own.

The login is asked for twice: RequireLoginMiddleware refuses a signed-out
request before routing (security/middleware.py), and each route names require_auth.
Either alone would do; a route that loses one is still closed. With GUEST_SEARCH
on, both let guests through on GUEST_API_PATHS only.
"""
from __future__ import annotations

import importlib
import re

import pytest
from fastapi import FastAPI
from fastapi.dependencies.utils import get_flat_dependant
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.requests import Request
from pydantic import SecretStr

from config.settings import settings_obj
from routers.deps import require_auth
from security.middleware import GUEST_API_PATHS, PUBLIC_API_PATHS
from security.sessions import NotSignedInError

# Who is asking comes from the session only. A route that took one of these
# from the request would let a user name someone else.
IDENTITY_NAMES = {"uid", "user", "user_id", "github_id", "github_login", "sub"}


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """main.app, built as in production."""
    monkeypatch.setattr(settings_obj.sign_in, "SESSION_SECRET", SecretStr("test-secret-" + "x" * 40))
    monkeypatch.setattr(settings_obj.sign_in, "GITHUB_CLIENT_ID", "x")
    monkeypatch.setattr(settings_obj.sign_in, "GITHUB_CLIENT_SECRET", SecretStr("x"))
    monkeypatch.setattr(settings_obj.sign_in, "ALLOW_ANY_GITHUB_USER", True)
    monkeypatch.setattr(settings_obj.sign_in, "GITHUB_ORG", "")
    for name in ("METADATA_DB_NAME", "METADATA_DB_USER", "METADATA_DB_PASSWORD", "METADATA_DB_HOST"):
        monkeypatch.setenv(name, "x")
    return importlib.import_module("main").app


def _api_routes(app: FastAPI) -> list[APIRoute]:
    routes = [r for r in app.routes if isinstance(r, APIRoute) and r.path.startswith("/api")]
    assert len(routes) >= 6
    return routes


def _closed_routes(app: FastAPI) -> list[APIRoute]:
    return [r for r in _api_routes(app) if r.path not in PUBLIC_API_PATHS]


def _asks_for_login(route: APIRoute) -> bool:
    return any(d.call is require_auth for d in get_flat_dependant(route.dependant).dependencies)


def test_a_signed_out_request_is_refused_at_every_route(app: FastAPI) -> None:
    client = TestClient(app)   # not entered: no startup, no database
    closed = _closed_routes(app)
    assert closed
    for route in closed:
        path = re.sub(r"\{[^}]+\}", "x", route.path)
        for method in route.methods:
            reply = client.request(method, path)
            assert reply.status_code == NotSignedInError.status_code == 401, f"{method} {route.path}"
            assert reply.json() == {"detail": NotSignedInError.detail}


def test_every_closed_route_names_the_login_itself(app: FastAPI) -> None:
    missing = [f"{sorted(r.methods)} {r.path}" for r in _closed_routes(app) if not _asks_for_login(r)]
    assert missing == []


def test_the_public_paths_are_routes_that_ask_for_no_login(app: FastAPI) -> None:
    by_path = {r.path: r for r in _api_routes(app)}
    assert PUBLIC_API_PATHS <= set(by_path), "a public path that is no route"
    assert [path for path in PUBLIC_API_PATHS if _asks_for_login(by_path[path])] == []


def test_no_route_takes_the_asker_from_the_request(app: FastAPI) -> None:
    spec = app.openapi()
    schemas = spec.get("components", {}).get("schemas", {})
    taken = []
    for path, operations in spec["paths"].items():
        for method, operation in operations.items():
            names = {p["name"] for p in operation.get("parameters", [])}
            for content in operation.get("requestBody", {}).get("content", {}).values():
                ref = content.get("schema", {}).get("$ref", "")
                names |= set(schemas.get(ref.rsplit("/", 1)[-1], {}).get("properties", {}))
            taken += [f"{method.upper()} {path}: {name}" for name in sorted(names & IDENTITY_NAMES)]
    assert taken == []


def test_the_guest_paths_are_routes(app: FastAPI) -> None:
    assert GUEST_API_PATHS <= {r.path for r in _api_routes(app)}


def test_guests_reach_only_the_guest_paths(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings_obj, "GUEST_SEARCH", True)
    client = TestClient(app, raise_server_exceptions=False)
    for route in _closed_routes(app):
        path = re.sub(r"\{[^}]+\}", "x", route.path)
        for method in route.methods:
            reply = client.request(method, path)
            if route.path in GUEST_API_PATHS:
                # Past both login checks; what follows needs a database.
                assert reply.status_code != 401, f"{method} {route.path}"
            else:
                assert reply.status_code == 401, f"{method} {route.path}"


@pytest.mark.parametrize("guests_on, path, guest_allowed", [
    (True, "/api/query", True),
    (True, "/api/query/abc", True),
    (True, "/api/history", False),
    (True, "/api/auth/me", False),
    (False, "/api/query", False),
])
def test_require_auth_lets_guests_through_only_where_open(
    monkeypatch: pytest.MonkeyPatch, guests_on: bool, path: str, guest_allowed: bool
) -> None:
    """The route's own check, without the middleware in front of it."""
    monkeypatch.setattr(settings_obj, "GUEST_SEARCH", guests_on)
    request = Request({"type": "http", "method": "GET", "path": path, "headers": [], "session": {}})
    if guest_allowed:
        assert require_auth(request) is None
    else:
        with pytest.raises(NotSignedInError):
            require_auth(request)


def test_a_guest_searches_and_is_refused_the_history(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the real middleware stack, signed out."""
    from routers.deps import get_db
    from routers.schemas import QueryResponse
    from security import rate_limits
    from search_pipeline.retrieve import search
    from services.stores import query_log, search_history
    from services.stores.saved_sql import SavedSql

    monkeypatch.setattr(settings_obj, "GUEST_SEARCH", True)
    rate_limits.reset()
    asked: list[str] = []

    async def ask(session, question):
        asked.append(question)
        response = QueryResponse(message="1", translation=None, datasets=[], query_id="q",
                                 total=1, page=1, page_size=20, has_more=False)
        facts = query_log.SearchFacts(SavedSql(sql="SELECT 1"), 1, from_cache=False,
                                      relaxed=False, self_corrected=False, fallback=False)
        return search.Answered(response, facts)

    async def record(session, github_id, question, answer):
        assert github_id is None  # a guest has no account to save under
        return None

    async def no_db():
        yield None

    logged: list[query_log.Entry] = []

    async def write(entry, finished):
        logged.append(entry)

    monkeypatch.setattr(search, "ask", ask)
    monkeypatch.setattr(search_history, "record", record)
    monkeypatch.setattr(query_log, "write", write)
    app.dependency_overrides[get_db] = no_db
    try:
        client = TestClient(app)
        reply = client.post("/api/query", json={"question": "resting-state fMRI"})
        assert reply.status_code == 200
        assert reply.json()["history_id"] is None
        assert asked == ["resting-state fMRI"]
        assert [entry.question for entry in logged] == ["resting-state fMRI"]  # a guest's search is logged too
        for method, path in (("GET", "/api/history"), ("PUT", "/api/history/enabled"), ("GET", "/api/auth/me")):
            assert client.request(method, path).status_code == 401, path
    finally:
        app.dependency_overrides.clear()
        rate_limits.reset()
