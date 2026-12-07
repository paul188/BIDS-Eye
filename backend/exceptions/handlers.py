"""
exceptions/handlers.py
----------------------
Turns errors into HTTP responses. main.py adds these handlers to the app;
tests add them to their own small apps.

- DomainError (exceptions/domain.py): its own status, ``detail`` and
  headers. Logged here as a warning (4xx) or as an error with traceback
  (5xx).
- Anything else (a bug, or an internal failure no caller handled):
  a plain 500 with INTERNAL_ERROR_DETAIL, never the exception's message.
  Starlette re-raises it after answering, so the server still logs the
  traceback.

FastAPI's own answers are unchanged: 404/405 for unknown routes, 422 for an
invalid request body.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from observability import request_log
from exceptions.domain import DomainError

INTERNAL_ERROR_STATUS = 500
INTERNAL_ERROR_DETAIL = "The request could not be completed."

log = logging.getLogger(__name__)


async def domain_error_response(request: Request, exc: DomainError) -> JSONResponse:
    """The error's answer, in the same ``{"detail": ...}`` body that
    FastAPI's own errors give, so the frontend reads both alike."""
    line = "%s %s -> %d %s: %s"
    args = (request.method, request.url.path, exc.status_code, type(exc).__name__, exc)
    if exc.status_code >= 500:
        log.error(line, *args, exc_info=exc)
    else:
        log.warning(line, *args)
    return JSONResponse(
        status_code=exc.status_code, content={"detail": exc.detail}, headers=exc.headers
    )


async def internal_error_response(request: Request, exc: Exception) -> JSONResponse:
    """The plain 500 for any exception that is not a DomainError."""
    # Sent outside the request-ID middleware, so the header is added here.
    return JSONResponse(
        status_code=INTERNAL_ERROR_STATUS,
        content={"detail": INTERNAL_ERROR_DETAIL},
        headers=request_log.id_header(request.scope),
    )


def add_error_handlers(app: FastAPI) -> None:
    # Starlette types every handler as taking any Exception; it calls this one
    # only for a DomainError.
    app.add_exception_handler(DomainError, domain_error_response)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, internal_error_response)
