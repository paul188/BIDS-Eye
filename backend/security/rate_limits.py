"""One rate limiter for the whole API, with a budget per kind of request.

Every /api route declares what it costs by depending on exactly one limiter
(tests/security/test_rate_limits.py checks that no route is left out):

    @search_router.post("/page", dependencies=[rate_limit(Category.PAGE)])

A search runs a language-model call and costs money, a page of results runs
SQL, a page refresh or a status poll costs nearly nothing, so each category
has its own windows instead of one shared quota:

    LIGHT   120 per minute         /auth/me, /auth/logout, /catalogue
    LOGIN    10 per minute         /auth/github, /auth/github/callback (call GitHub)
    PAGE     60 per minute         GET /query/{query_id}
    SEARCH   10 per minute and DAILY_MESSAGE_LIMIT (20) per UTC day   POST /query

Requests are counted per signed-in user, or per client address for the few
public routes. ADMIN_GITHUB_LOGINS are exempt from the daily search cap only.

Guests (signed out, GUEST_SEARCH on; security/middleware.py) get the same
windows, counted per client address, and one more: GUEST_DAILY_SEARCH_LIMIT_ALL
(300) searches per UTC day for all guests together, so many addresses cannot
run up the language-model bill. Signed-in users do not count against it.

Counts live in memory: one uvicorn process serves the API (backend/Dockerfile,
like the query cache and the in-flight searches in search_pipeline/retrieve/search.py), so a
dict sees every request (tests/test_single_process.py fails if the Dockerfile or
a Compose file would start more). A restart starts all counts from zero.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from fastapi import Depends, Request

from config.settings import settings_obj
from exceptions.domain import DomainError

MINUTE = 60
DAY = 24 * 3600


class Category(Enum):
    LIGHT = "light"
    LOGIN = "login"
    PAGE = "page"
    SEARCH = "search"


@dataclass(frozen=True)
class Window:
    limit: int
    seconds: int
    admins_exempt: bool = False
    # Counted once for all guests together, not per client; guests only.
    shared: bool = False

    @property
    def name(self) -> str:
        return "day" if self.seconds == DAY else "minute" if self.seconds == MINUTE else f"{self.seconds}s"


def _daily_search_limit() -> int:
    return settings_obj.DAILY_MESSAGE_LIMIT


def _admin_logins() -> frozenset[str]:
    return settings_obj.admin_logins


def _guest_daily_search_limit_all() -> int:
    return settings_obj.GUEST_DAILY_SEARCH_LIMIT_ALL


LIMITS: dict[Category, tuple[Window, ...]] = {
    Category.LIGHT: (Window(120, MINUTE),),
    Category.LOGIN: (Window(10, MINUTE),),
    Category.PAGE: (Window(60, MINUTE),),
    Category.SEARCH: (
        Window(10, MINUTE),
        Window(_daily_search_limit(), DAY, admins_exempt=True),
        Window(_guest_daily_search_limit_all(), DAY, shared=True),
    ),
}
ADMIN_LOGINS = _admin_logins()
ALL_GUESTS = "guests"


class RateLimitError(DomainError, status_code=429, detail={"code": "rate_limit_exceeded"}):
    """A window of the request's category is used up.

    ``detail`` says which (code, category, window, limit, retry_after; read by
    the frontend's class of the same name in api/index.ts) and the
    Retry-After header when, so both are passed when it is raised.
    """


# (client, category, window seconds) -> (window number, requests counted in it).
# Fixed windows aligned to the epoch, so the day window resets at UTC midnight.
_counts: dict[tuple[str, Category, int], tuple[int, int]] = {}
_PRUNE_EVERY = 1000
_calls_since_prune = 0


@dataclass(frozen=True)
class _Client:
    """Who a request is counted against."""
    key: str
    is_admin: bool = False
    is_guest: bool = False


def _client(request: Request) -> _Client:
    user = getattr(request.state, "user", None)
    if isinstance(user, dict) and user.get("sub"):
        return _Client(f"user:{user['sub']}", is_admin=user["sub"] in ADMIN_LOGINS)
    # nginx overwrites X-Real-IP with the real address; the backend's port is
    # not published, so nothing else can reach it to set the header.
    address = request.headers.get("x-real-ip") or (request.client.host if request.client else "?")
    return _Client(f"ip:{address}", is_guest=True)


def _windows(category: Category, client: _Client) -> list[Window]:
    return [
        w for w in LIMITS[category]
        if not (client.is_admin and w.admins_exempt) and (client.is_guest or not w.shared)
    ]


def _key(client: _Client, category: Category, window: Window) -> tuple[str, Category, int]:
    return (ALL_GUESTS if window.shared else client.key, category, window.seconds)


def _prune(now: float) -> None:
    stale = [key for key, (number, _) in _counts.items() if number < int(now // key[2])]
    for key in stale:
        del _counts[key]


class RateLimit:
    """The dependency behind rate_limit(category). Async on purpose: it runs on
    the event loop, so checking and counting cannot interleave between requests."""

    def __init__(self, category: Category) -> None:
        self.category = category

    async def __call__(self, request: Request) -> None:
        global _calls_since_prune
        client = _client(request)
        now = time.time()
        windows = _windows(self.category, client)

        # Check every window before counting, so a refused request uses nothing.
        for window in windows:
            number = int(now // window.seconds)
            key = _key(client, self.category, window)
            seen_number, count = _counts.get(key, (number, 0))
            if seen_number == number and count >= window.limit:
                reset_at = (number + 1) * window.seconds
                raise RateLimitError(
                    f"{key[0]} used {window.limit} {self.category.value} per {window.name}",
                    detail={
                        "code": "rate_limit_exceeded",
                        "category": self.category.value,
                        "window": window.name,
                        "limit": window.limit,
                        "retry_after": datetime.fromtimestamp(reset_at, timezone.utc).isoformat(),
                        # Read by the frontend to suggest signing in (InputBar.vue).
                        "guest": client.is_guest,
                        "shared": window.shared,
                    },
                    headers={"Retry-After": str(max(1, int(reset_at - now) + 1))},
                )

        for window in windows:
            number = int(now // window.seconds)
            key = _key(client, self.category, window)
            seen_number, count = _counts.get(key, (number, 0))
            _counts[key] = (number, count + 1 if seen_number == number else 1)

        _calls_since_prune += 1
        if _calls_since_prune >= _PRUNE_EVERY:
            _calls_since_prune = 0
            _prune(now)


def rate_limit(category: Category):
    """The Depends(...) a route lists in its dependencies to declare its cost."""
    return Depends(RateLimit(category))


def reset() -> None:
    """Forget all counts (tests)."""
    _counts.clear()
