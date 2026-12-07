"""The server-side twins of the search page's guards: one search per question
while it runs, whoever asks it (search_pipeline/retrieve/search.py ``_in_flight``), and no
blank questions (schemas.QueryRequest). Who asked is not recorded:
tests/test_query_logging.py."""
from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

import routers.search as query_router
from security.rate_limits import RateLimitError
from routers.schemas import QueryRequest, QueryResponse
from search_pipeline.retrieve import search
from services.stores import query_log
from services.stores.saved_sql import SavedSql


def _answered(total: int) -> search.Answered:
    response = QueryResponse(message=f"{total}", translation=None, datasets=[], query_id="q",
                             total=total, page=1, page_size=20, has_more=False)
    facts = query_log.SearchFacts(SavedSql(sql="SELECT 1"), total, from_cache=False,
                                  relaxed=False, self_corrected=False, fallback=False)
    return search.Answered(response, facts)


def _ask(question: str):
    """The route called directly, without HTTP (so no query_log row is written)."""
    return query_router.query_datasets(QueryRequest(question=question), None, None, query_log.Entry())


def _counting_search(monkeypatch, *, fail_with: Exception | None = None) -> list[str]:
    """Replace one search with a slow fake that counts its runs."""
    runs: list[str] = []

    async def fake(session, question):
        runs.append(question)
        await asyncio.sleep(0.05)
        if fail_with is not None:
            raise fail_with
        return _answered(len(runs))

    monkeypatch.setattr(search, "answer_question", fake)
    return runs


def test_the_same_question_while_it_runs_is_answered_by_the_running_search(monkeypatch):
    runs = _counting_search(monkeypatch)

    async def scenario():
        return await asyncio.gather(
            _ask("drawings or art"),
            # Case, spacing and end punctuation do not make it another question.
            _ask("  Drawings  or art?"),
            _ask("drawings or art"),
        )

    first, second, third = asyncio.run(scenario())
    assert runs == ["drawings or art"]          # one search, one daily search charged
    assert first.answer is second.answer is third.answer
    assert len(search._in_flight) == 0


def test_another_user_asking_the_same_question_shares_the_search(monkeypatch):
    runs = _counting_search(monkeypatch)

    async def scenario():
        return await asyncio.gather(
            _ask("art"),
            _ask("Art?"),
        )

    first, second = asyncio.run(scenario())
    assert runs == ["art"]
    assert first.answer is second.answer
    assert len(search._in_flight) == 0


def test_other_questions_run_their_own_search(monkeypatch):
    runs = _counting_search(monkeypatch)

    async def scenario():
        await asyncio.gather(
            _ask("art"),
            _ask("music"),
        )

    asyncio.run(scenario())
    assert sorted(runs) == ["art", "music"]


def test_asking_again_after_the_search_finished_runs_it_again(monkeypatch):
    runs = _counting_search(monkeypatch)
    for _ in range(2):
        asyncio.run(_ask("art"))
    assert runs == ["art", "art"]


def test_an_error_reaches_the_waiting_request_too(monkeypatch):
    limit = RateLimitError("search per minute used up")
    runs = _counting_search(monkeypatch, fail_with=limit)

    async def scenario():
        return await asyncio.gather(
            _ask("art"),
            _ask("art"),
            return_exceptions=True,
        )

    results = asyncio.run(scenario())
    assert runs == ["art"]
    assert all(r is limit for r in results)
    assert len(search._in_flight) == 0


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_blank_questions_are_refused(question):
    with pytest.raises(ValidationError):
        QueryRequest(question=question)


def test_questions_are_trimmed_and_capped():
    assert QueryRequest(question="  art  ").question == "art"
    QueryRequest(question="x" * 2000)
    with pytest.raises(ValidationError):
        QueryRequest(question="x" * 2001)
