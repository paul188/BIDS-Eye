"""
routers/search.py
-----------------
The search endpoints. POST /query answers a natural-language question with
the first page of matching datasets and a ``query_id``; GET /query/{query_id}
fetches further pages of that query. The search itself is search_pipeline/retrieve/search.py,
the further pages search_pipeline/retrieve/pagination.py;
this module does the HTTP side: authentication, rate limits, the search's
query_log row (services/stores/query_log.py, written after the answer is
sent), and saving the answer for a user who turned their history on
(services/stores/search_history.py). Both routes are open to guests when
GUEST_SEARCH is on (security/middleware.py, GUEST_API_PATHS). A busy or
expired search raises a DomainError (exceptions/domain.py), which main.py answers; nothing here
catches it.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Response

from routers.deps import AsyncSessionDep, GithubIdDep
from security.rate_limits import Category, rate_limit
from routers.schemas import QueryRequest, QueryResponse, SearchReply
from search_pipeline.retrieve import pagination, search
from services.stores import query_log, search_history

search_router = APIRouter(prefix="/query", tags=["query"])

@search_router.post("", dependencies=[rate_limit(Category.SEARCH)])
async def query_datasets(
    body: QueryRequest,
    session: AsyncSessionDep,
    github_id: GithubIdDep,
    logged: query_log.EntryDep,
) -> SearchReply:
    """
    Submit a natural-language question and receive the first page of matching
    BIDS datasets, plus a ``query_id`` for paging through the rest.

    A question that is already being searched for, by anyone, gets that
    search's answer (or error) without another language-model call
    (search_pipeline/retrieve/search.py ask). The rate limit (security/rate_limits.py, SEARCH) still
    counts it, since it ran before this function.

    The search itself does not know who asked. Only here, and only for a user
    who turned their history on, is the answer saved under their account;
    ``history_id`` then names the saved entry. A guest has none.

    Every request that gets this far has a query_log row, a failed one too
    (with the error's class); a request the rate limit refused has none.
    """
    with logged.search(body.question):
        answered = await search.ask(session, body.question)
        logged.found(answered.facts, shared=answered.shared)
        history_id = await search_history.record(
            session, github_id, body.question, answered.response)
    return SearchReply(answer=answered.response, history_id=history_id)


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
