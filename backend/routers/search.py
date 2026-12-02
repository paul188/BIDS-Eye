"""
routers/search.py
-----------------
The search endpoints. POST /query answers a natural-language question with
the first page of matching datasets and a ``query_id``; GET /query/{query_id}
fetches further pages of that query. The search itself is services/search/search.py,
the further pages services/search/pagination.py;
this module does the HTTP side: authentication, rate limits, and saving the
answer for a user who turned their history on
(services/stores/search_history.py). A busy or expired search raises a
DomainError (exceptions/domain.py), which main.py answers; nothing here
catches it.
"""

from __future__ import annotations

from typing import Annotated, Optional

from fastapi import APIRouter, Path, Response
from pydantic import BaseModel, StringConstraints

from deps import AsyncSessionDep, GithubIdDep
from security.rate_limits import Category, rate_limit
from services.results.display.result_page import QueryResponse
from services.search import pagination, search
from services.stores import search_history


class QueryRequest(BaseModel):
    # The frontend sends nothing blank and at most 2000 characters; the same
    # rules here, so no search (and no daily search) is spent on whitespace.
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class SearchReply(BaseModel):
    """POST /query: the search's answer, the same for everyone who asked, and
    where it was saved for this user."""
    answer: QueryResponse
    # The search_history row the answer was saved as; None for a user who
    # has not turned the history on (services/stores/search_history.py).
    history_id: Optional[str] = None


search_router = APIRouter(prefix="/query", tags=["query"])

@search_router.post("", dependencies=[rate_limit(Category.SEARCH)])
async def query_datasets(
    body: QueryRequest,
    session: AsyncSessionDep,
    github_id: GithubIdDep,
) -> SearchReply:
    """
    Submit a natural-language question and receive the first page of matching
    BIDS datasets, plus a ``query_id`` for paging through the rest.

    A question that is already being searched for, by anyone, gets that
    search's answer (or error) without another language-model call
    (services/search/search.py ask). The rate limit (security/rate_limits.py, SEARCH) still
    counts it, since it ran before this function.

    The search itself does not know who asked. Only here, and only for a user
    who turned their history on, is the answer saved under their account;
    ``history_id`` then names the saved entry.
    """
    answer = await search.ask(session, body.question)
    history_id = await search_history.record(session, github_id, body.question, answer)
    return SearchReply(answer=answer, history_id=history_id)


@search_router.get("/{query_id}", dependencies=[rate_limit(Category.PAGE)])
async def query_page(
    # uuid4().hex, 32 characters (services/stores/open_searches.py);
    # anything much longer is not one of ours.
    query_id: Annotated[str, Path(max_length=64)],
    session: AsyncSessionDep,
    http_response: Response,
    page: int = 1,
    page_size: int = 20,
) -> QueryResponse:
    """Fetch another page of an already-translated query, reusing its cached base
    SQL (no new LLM call)."""
    answer = await pagination.next_page(session, query_id, page, page_size)
    http_response.headers["Cache-Control"] = "private"
    return answer
