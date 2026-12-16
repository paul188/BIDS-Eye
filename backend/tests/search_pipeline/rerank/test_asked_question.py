"""The question the re-ranker's judge reads: misspelt words as the search spells them."""
from __future__ import annotations

import asyncio
from uuid import UUID

import pytest

from config.settings import settings_obj
from contracts.rank_query import RankQuery
from search_pipeline.rerank.asked_question import with_searched_spelling


@pytest.mark.parametrize("question, searched, read", [
    ("resting state stoke", ["resting", "state", "stroke", "infarct"], "resting state stroke"),
    ("Parkinsno patients", ["diagnosis: Parkinson"], "parkinson patients"),   # two letters swapped
    ("stroke eeg", ["stroke", "stoke"], "stroke eeg"),          # spelt as the search spells it
    ("house navigation", ["mouse"], "house navigation"),        # another first letter
    ("strokes in adults", ["stroke", "adult"], "strokes in adults"),          # a plural
    ("fear", ["feat"], "fear"),                                 # too short to tell
    ("stroe", ["stroke", "store"], "stroe"),                    # two words are as near
    ("7T fMRI, 20+ subjects", ["fmri"], "7T fMRI, 20+ subjects"),
    ("stoke", [], "stoke"),
])
def test_only_a_clear_misspelling_is_replaced(question: str, searched: list, read: str) -> None:
    assert with_searched_spelling(question, searched) == read


def test_a_typo_reaches_the_judge_corrected(monkeypatch) -> None:
    from search_pipeline.retrieve import search_runner
    from services.stores.open_searches import OpenSearch

    dataset = "00000000-0000-0000-0000-000000000001"

    class _Rows:
        def mappings(self):
            return self

        def all(self):
            return [{"id": UUID(dataset), "uncertain_level": 1, "uncertain_reasons": "unsure"}]

    class _Session:
        def begin_nested(self):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def execute(self, statement, params=None):
            return _Rows()

    asked = []

    async def judged(session, ids, question, interpretation, context):
        asked.append(question)

    monkeypatch.setattr(settings_obj.switches, "RERANK_CONFIRMED", False)
    monkeypatch.setattr(search_runner, "should_rerank", lambda *a: True)
    monkeypatch.setattr(search_runner, "rerank_candidates", judged)
    monkeypatch.setattr(search_runner.open_search_store, "update", lambda *a: None)
    cached = OpenSearch(base_sql="SELECT d.id FROM bids_datasets d", params={}, scored_filters=[],
                        apply_relevance=True, total=2, rank_query=RankQuery(stemmed="(resting <-> state) | stroke"))
    asyncio.run(search_runner.rerank_once(_Session(), "qid", cached, "resting state stoke", 2))
    assert asked == ["resting state stroke"]
