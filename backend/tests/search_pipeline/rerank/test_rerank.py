from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from uuid import UUID

import pytest

from llm_client import LLMAllFailedError
from config.settings import settings_obj
from contracts.rerank import RerankOrder
from search_pipeline.rerank import rerank
from services.database_stats.database_stats import database_stats
from tests.helpers import full_coverage
from search_pipeline.compile.sql_rewriter import SqlRewriteService
from search_pipeline.rank.page_sql import build_page_sql
from contracts.rank_query import RankQuery

IDS = [str(UUID(int=i)) for i in range(1, 7)]
BASE = (
    "SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o "
    "ON o.dataset_id = d.id AND o.subject IS NOT NULL GROUP BY d.id"
)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(settings_obj.switches, "RERANK_ENABLED", True)
    database_stats.coverage = full_coverage({"readme_text", "dx_status"})
    yield
    database_stats.coverage = full_coverage(())


def test_order_puts_good_matches_first_and_misses_last() -> None:
    scores = {IDS[0]: 1, IDS[1]: 3, IDS[2]: 0, IDS[3]: 3, IDS[4]: 2}
    result = rerank.order_from_scores(IDS, scores)
    assert result.ordered_ids == [IDS[1], IDS[3], IDS[4], IDS[0]]   # ties keep SQL order
    assert result.demoted_ids == [IDS[2]]
    assert IDS[5] not in result.scores                               # not judged → middle


def test_scores_out_of_range_or_malformed_are_ignored() -> None:
    raw = json.dumps({"judgments": [{"n": 1, "score": 3}, {"n": 9, "score": 3},
                                    {"n": 2, "score": 7}, {"n": "x"}, {"n": 3, "score": 0}]})
    assert rerank.parse_scores(raw, 3) == {1: 3, 3: 0}


def test_candidate_description_prefers_the_profile() -> None:
    with_profile = rerank.describe(
        {"name": "Reward in BD", "llm_profile": "EEG study of reward in bipolar disorder.",
         "dx_status": "Bipolar", "readme_excerpt": "raw readme"},
        {"datatypes": ["eeg"], "tasks": ["mid"], "subjects": 60},
    )
    assert "Description: EEG study" in with_profile and "raw readme" not in with_profile
    assert "Modalities: eeg" in with_profile and "Subjects: 60" in with_profile
    without = rerank.describe({"name": "X", "dx_status": "Epilepsy", "readme_excerpt": "We  recorded\niEEG"}, None)
    assert "Diagnosis field: Epilepsy" in without and "README opening: We recorded iEEG" in without


def test_should_rerank_respects_order_requests_fallback_and_switch(monkeypatch) -> None:
    assert rerank.should_rerank(True, 10, False)
    assert not rerank.should_rerank(False, 10, False)     # user asked for an order / top N
    assert not rerank.should_rerank(True, 10, True)       # fallback sample
    assert not rerank.should_rerank(True, 1, False)
    monkeypatch.setattr(settings_obj.switches, "RERANK_ENABLED", False)
    assert not rerank.should_rerank(True, 10, False)
    monkeypatch.setattr(settings_obj.switches, "RERANK_ENABLED", False)
    assert not rerank.should_rerank(True, 10, False)   # off unless switched on


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows


class _Session:
    def __init__(self):
        self.sql = []

    async def execute(self, statement, params=None):
        sql = str(statement)
        self.sql.append(sql)
        if "FROM bids_objects" in sql:
            return _Result([{"dataset_id": UUID(i), "datatypes": ["eeg"], "tasks": [], "subjects": 5}
                            for i in IDS])
        return _Result([{"id": UUID(i), "accession_id": f"ds{n}", "name": f"Dataset {n}",
                         "llm_profile": f"profile {n}", "readme_excerpt": "readme"}
                        for n, i in enumerate(IDS)])

    def begin_nested(self):
        return contextlib.nullcontext()


def test_rerank_judges_in_parallel_batches(monkeypatch) -> None:
    monkeypatch.setattr(settings_obj.rerank, "RERANK_BATCH", 4)
    prompts = []

    def fake_judge(question, interpretation, descriptions, cfg):
        prompts.append(descriptions)
        # Score by the dataset number in the profile: higher number, better.
        return {n: (int(re.search(r"profile (\d)", d).group(1)) % 4)
                for n, d in enumerate(descriptions, start=1)}

    monkeypatch.setattr(rerank, "_judge_batch", fake_judge)
    session = _Session()
    result = asyncio.run(rerank.rerank_candidates(session, IDS, "bipolar EEG", "EEG in bipolar"))
    assert [len(p) for p in prompts] == [4, 2]
    # profiles 0..5 → scores 0,1,2,3,0,1
    assert result.ordered_ids == [IDS[3], IDS[2], IDS[1], IDS[5]]
    assert result.demoted_ids == [IDS[0], IDS[4]]
    assert "d.llm_profile" in session.sql[0] and "left(d.readme_text, 700)" in session.sql[0]


def test_rerank_gives_up_quietly_on_errors_and_timeouts(monkeypatch) -> None:
    def broken(*args):
        raise LLMAllFailedError("gemini/x: 503 UNAVAILABLE")

    monkeypatch.setattr(rerank, "_judge_batch", broken)
    assert asyncio.run(rerank.rerank_candidates(_Session(), IDS, "q")) is None

    monkeypatch.setattr(settings_obj.rerank, "RERANK_TIMEOUT_SECONDS", 0.2)

    def slow(*args):
        time.sleep(1)
        return {1: 3}

    monkeypatch.setattr(rerank, "_judge_batch", slow)
    started = time.monotonic()
    assert asyncio.run(rerank.rerank_candidates(_Session(), IDS, "q")) is None
    assert time.monotonic() - started < 1.5


def test_page_sql_applies_the_reranked_order_after_sqlglot() -> None:
    base = SqlRewriteService().rewrite_generated_sql(BASE).sql
    sql, params = build_page_sql(base, [], True, 20, 0, rank_query=RankQuery("bipolar"),
                                 rerank=RerankOrder(ordered=[IDS[2], IDS[0]], demoted=[IDS[1]]))
    assert params["_rr_top"] == [IDS[2], IDS[0]] and params["_rr_low"] == [IDS[1]]
    assert ":_rr_top" in sql and "%(" not in sql
    assert re.search(r"ORDER BY CASE WHEN page_result.id = ANY", sql)
    assert "page_result.relevance_score + page_result.text_rank DESC" in sql

    # Without relevance columns the order falls back to subject count.
    plain, _ = build_page_sql(base, [], True, 20, 0, rerank=RerankOrder(ordered=[IDS[0]]))
    assert "relevance_score" not in plain and "subject_count DESC" in plain
    # No re-ranking: no ORDER BY added.
    untouched, params = build_page_sql(base, [], True, 20, 0)
    assert "_rr_top" not in untouched and set(params) == {"_limit", "_offset"}


def test_a_bug_in_judging_a_batch_is_raised(monkeypatch) -> None:
    def broken(*args):
        raise KeyError("score")

    monkeypatch.setattr(rerank, "_judge_batch", broken)
    with pytest.raises(KeyError):
        asyncio.run(rerank.rerank_candidates(_Session(), IDS, "q"))


def test_candidates_that_cannot_be_read_skip_the_reranking_in_a_savepoint() -> None:
    from sqlalchemy.exc import OperationalError

    class _Failing(_Session):
        def __init__(self):
            super().__init__()
            self.savepoints = []

        def begin_nested(self):
            session = self

            class _Savepoint:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    session.savepoints.append("rolled back" if exc_type else "released")
                    return False
            return _Savepoint()

        async def execute(self, statement, params=None):
            raise OperationalError("SELECT", {}, Exception("connection reset"))

    session = _Failing()
    assert asyncio.run(rerank.rerank_candidates(session, IDS, "q")) is None
    assert session.savepoints == ["rolled back"]


def test_the_card_carries_the_facts_chosen_for_it() -> None:
    facts = rerank.Facts(settings={"Manufacturer": ["GE", "Philips"]}, unsure="Beck scores not recorded",
                         columns=["BDI", "MADRS"], file_kinds=["headshape", "task_events"],
                         paper_title="Neurofeedback in depression", paper_abstract="Six patients …")
    card = rerank.describe({"name": "rt-fMRI", "llm_profile": "Neurofeedback."}, None, facts)
    assert "Recorded: Manufacturer GE, Philips" in card
    assert "Search could not confirm: Beck scores not recorded" in card
    assert "participants.tsv columns: BDI, MADRS" in card
    assert "File kinds: headshape, task_events" in card
    assert "Own paper: Neurofeedback in depression — Six patients …" in card
    assert "Recorded" not in rerank.describe({"name": "X"}, None, rerank.Facts())


def test_participant_columns_are_shown_once_per_stem() -> None:
    names = ["PANAS_ses-01_aft_neg", "PANAS_ses-02_bef_pos", "BDI-pre", "BDI-post", "_sex_raw", "IQ_Raven"]
    assert rerank.column_stems(names) == ["BDI", "IQ", "PANAS"]
    assert rerank.column_stems([f"q{i}" for i in range(20)], limit=3)[-1] == "…"


def test_only_uncertain_rows_judged_0_are_rejected() -> None:
    scores = {IDS[0]: 0, IDS[1]: 0, IDS[2]: 3}
    result = rerank.order_from_scores(IDS, scores, unsure=[IDS[1], IDS[2]])
    assert result.demoted_ids == [IDS[0], IDS[1]]
    assert result.unsure_rejected == [IDS[1]]   # IDS[0] was confirmed by the search


def test_context_reaches_the_prompt_and_marks_the_unsure(monkeypatch) -> None:
    seen = []

    def judge(question, interpretation, descriptions, cfg):
        seen.append((interpretation, descriptions))
        return dict.fromkeys(range(1, len(descriptions) + 1), 0)

    class _Facts(_Session):
        async def execute(self, statement, params=None):
            sql = str(statement)
            self.sql.append(sql)
            if "bids_sidecar_values" in sql:
                return _Result([{"dataset_id": UUID(IDS[1]), "key": "Manufacturer", "vals": ["GE"]}])
            if "json_object_keys" in sql:
                return _Result([{"dataset_id": UUID(IDS[0]), "columns": ["BDI-pre", "BDI-post"]}])
            if "bids_dataset_facets" in sql:
                return _Result([{"dataset_id": UUID(IDS[0]), "suffixes": ["headshape"]}])
            if "bids_dataset_papers" in sql:
                return _Result([{"dataset_id": UUID(IDS[0]), "title": "Mapping cortex", "abstract": "epilepsy"}])
            return await super().execute(statement, params)

    monkeypatch.setattr(rerank, "_judge_batch", judge)
    context = rerank.Context(requirements=["Diagnosis: depression"], sidecar_keys=["Manufacturer"],
                             unsure={IDS[0]: "Beck scores not recorded"})
    session = _Facts()
    result = asyncio.run(rerank.rerank_candidates(session, IDS, "q", "depression with BDI", context))
    interpretation, cards = seen[0]
    assert interpretation == "depression with BDI\nConditions the search applied:\n- Diagnosis: depression"
    assert "Search could not confirm: Beck scores not recorded" in cards[0]
    assert "participants.tsv columns: BDI" in cards[0] and "File kinds: headshape" in cards[0]
    # "profile 0" is a thin text, so the abstract is shown.
    assert "Own paper: Mapping cortex — epilepsy" in cards[0]
    assert "Recorded: Manufacturer GE" in cards[1] and "participants.tsv" not in cards[1]
    assert result.unsure_rejected == [IDS[0]]
    # Rows the search confirmed are not looked up beyond their settings.
    assert sum("json_object_keys" in sql for sql in session.sql) == 1


def test_no_context_no_extra_reads(monkeypatch) -> None:
    monkeypatch.setattr(rerank, "_judge_batch", lambda *a: {1: 3})
    session = _Session()
    asyncio.run(rerank.rerank_candidates(session, IDS, "q"))
    assert len(session.sql) == 2   # the cards and the file summary


def test_page_sql_leaves_out_hidden_rows() -> None:
    base = SqlRewriteService().rewrite_generated_sql(BASE).sql
    sql, params = build_page_sql(base, [], True, 20, 0, rerank=RerankOrder(ordered=[IDS[0]], hidden=[IDS[3]]))
    assert params["_rr_hide"] == [IDS[3]]
    assert "WHERE NOT page_result.id = ANY(CAST(:_rr_hide AS uuid[]))" in sql
    assert sql.index(":_rr_hide") < sql.index("ORDER BY")
    _, params = build_page_sql(base, [], True, 20, 0, rerank=RerankOrder(ordered=[IDS[0]]))
    assert "_rr_hide" not in params


@pytest.mark.parametrize("hide", [False, True])
def test_rerank_once_hides_rejected_uncertain_rows_only_when_switched_on(monkeypatch, hide) -> None:
    from search_pipeline.retrieve import search_runner
    from services.stores.open_searches import OpenSearch

    monkeypatch.setattr(settings_obj.switches, "RERANK_HIDE_UNSURE", hide)
    monkeypatch.setattr(settings_obj.switches, "RERANK_CONFIRMED", True)
    monkeypatch.setattr(search_runner, "should_rerank", lambda *a: True)

    async def judged(session, ids, question, interpretation, context):
        return rerank.order_from_scores([str(i) for i in ids], {IDS[0]: 0, IDS[1]: 0, IDS[2]: 2},
                                        list(context.unsure))

    monkeypatch.setattr(search_runner, "rerank_candidates", judged)
    monkeypatch.setattr(search_runner.open_search_store, "update", lambda *a: None)
    cached = OpenSearch(base_sql=SqlRewriteService().rewrite_generated_sql(BASE).sql,
                        params={}, scored_filters=[], apply_relevance=True, total=6)
    class _Candidates(_Session):
        async def execute(self, statement, params=None):
            return _Result([{"id": UUID(i), "uncertain_level": 1 if i == IDS[1] else 0,
                             "uncertain_reasons": "unsure" if i == IDS[1] else None} for i in IDS])

    total = asyncio.run(search_runner.rerank_once(_Candidates(), "qid", cached, "q", 6))
    if hide:
        assert total == 5 and cached.total == 5
        assert cached.rerank.hidden == [IDS[1]] and cached.rerank.demoted == [IDS[0]]
    else:
        assert total == 6 and cached.rerank.hidden == []
        assert cached.rerank.demoted == [IDS[0], IDS[1]]


def test_context_names_the_conditions_settings_and_unsure_rows() -> None:
    from search_pipeline.present import chips
    from search_pipeline.retrieve import search_runner
    from services.stores.open_searches import OpenSearch

    sql = ("SELECT d.id FROM bids_datasets d WHERE EXISTS (SELECT 1 FROM bids_objects o "
           "WHERE o.dataset_id = d.id AND o.other_entities ->> 'Manufacturer' ILIKE '%GE%')")
    assert chips.asked_sidecar_keys(sql) == ["Manufacturer"]
    assert chips.asked_sidecar_keys(None) == []
    cached = OpenSearch(base_sql=sql, params={}, scored_filters=[], apply_relevance=True, filter_sql=sql)
    rows = [{"id": UUID(IDS[0]), "uncertain_level": 0}, {"id": UUID(IDS[1]), "uncertain_level": 1,
                                                         "uncertain_reasons": "scanner not recorded"}]
    context = search_runner.rerank_context(rows, cached)
    assert context.sidecar_keys == ["Manufacturer"]
    assert context.unsure == {IDS[1]: "scanner not recorded"}
    assert len(context.requirements) == 1 and "GE" in context.requirements[0]


def test_the_judge_sees_the_values_a_chip_label_leaves_out():
    from types import SimpleNamespace
    from search_pipeline.retrieve.search_runner import _rest_of

    shortened = SimpleNamespace(values=["Epilepsy", "Focal epilepsy", "Absence epilepsy"], shown=1)
    assert _rest_of(shortened) == " or Focal epilepsy, Absence epilepsy"
    many = SimpleNamespace(values=[f"v{i}" for i in range(10)], shown=1)
    assert _rest_of(many) == " or v1, v2, v3, v4, v5, v6 …"
    group = SimpleNamespace(values=["a", "b"], shown=0)   # "Any diagnosis": named on the chip
    assert _rest_of(group) == _rest_of(SimpleNamespace(values=["a"], shown=1)) == ""


@pytest.mark.parametrize("unsure", [[], [IDS[1], IDS[3]]])
def test_rerank_once_judges_only_uncertain_rows_by_default(monkeypatch, unsure) -> None:
    from search_pipeline.retrieve import search_runner
    from services.stores.open_searches import OpenSearch

    monkeypatch.setattr(settings_obj.switches, "RERANK_HIDE_UNSURE", True)
    monkeypatch.setattr(settings_obj.switches, "RERANK_CONFIRMED", False)
    monkeypatch.setattr(search_runner, "should_rerank", lambda *a: True)
    asked = []

    async def judged(session, ids, question, interpretation, context):
        asked.append([str(i) for i in ids])
        return rerank.order_from_scores(asked[-1], {IDS[1]: 0, IDS[3]: 2}, list(context.unsure))

    monkeypatch.setattr(search_runner, "rerank_candidates", judged)
    monkeypatch.setattr(search_runner.open_search_store, "update", lambda *a: None)
    cached = OpenSearch(base_sql=SqlRewriteService().rewrite_generated_sql(BASE).sql,
                        params={}, scored_filters=[], apply_relevance=True, total=6)

    class _Candidates(_Session):
        async def execute(self, statement, params=None):
            return _Result([{"id": UUID(i), "uncertain_level": 1 if i in unsure else 0,
                             "uncertain_reasons": "unsure" if i in unsure else None} for i in IDS])

    total = asyncio.run(search_runner.rerank_once(_Candidates(), "qid", cached, "q", 6))
    if not unsure:   # nothing to judge: no call
        assert asked == [] and total == 6 and cached.rerank == RerankOrder()
    else:
        assert asked == [unsure] and total == 5
        assert cached.rerank.hidden == [IDS[1]] and cached.rerank.ordered == [IDS[3]]
