"""
exceptions/domain.py
--------------------
Errors the client is told about.

A DomainError is a failure (not a bug) with a fixed answer for the client:
a status code and a text. Each one is defined next to the code that raises
it, without importing FastAPI, and names its answer on the class line:

    class SearchExpiredError(DomainError, status_code=410, detail="..."):

exceptions/handlers.py turns it into the response, so no router catches
these and nothing raises HTTPException. The ones there are now:

    services/query_guard.py   SearchBusyError           503
    search_pipeline/retrieve/pagination.py
                              SearchExpiredError        410
    security/sessions.py      NotSignedInError          401
    routers/auth.py           OAuthStateError           400
    security/github_oauth.py  GitHubTokenError          400
                              GitHubLoginMissingError   502
                              NotInGitHubOrgError       403
                              GitHubOrgCheckError       502
                              GitHubUnreachableError    502
    security/rate_limits.py   RateLimitError            429
    services/stores/search_history.py
                              HistoryUnavailableError   503
                              HistoryEntryNotFoundError 404
    routers/history.py        SignInAgainError          409

The message (``str(exc)``) only goes to the log and may name internals; the
client sees only ``detail``. When the answer depends on the case
(RateLimitError: which limit, when to retry), pass ``detail`` and
``headers`` when raising.
"""
from __future__ import annotations

from typing import Any


class DomainError(Exception):
    """A failure (not a bug) that becomes an HTTP error response.

    A subclass sets its status code and the text the client sees on the class
    line (``status_code=410, detail="..."``). Leaving either out raises
    TypeError when the module is imported, so the mistake shows at startup,
    not at the first request.
    """

    status_code: int
    detail: Any
    headers: dict[str, str] | None = None

    def __init_subclass__(cls, *, status_code: int, detail: Any, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.status_code = status_code
        cls.detail = detail

    def __init__(
        self,
        message: str = "",
        *,
        detail: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        if detail is not None:
            self.detail = detail
        if headers is not None:
            self.headers = headers
