from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
_CRAWLER = ROOT / "ingest" / "openneuro-crawler"
if str(_CRAWLER) not in sys.path:
    sys.path.insert(0, str(_CRAWLER))

import text_terms  # noqa: E402
from services.translate import sql_rewriter  # noqa: E402
from services.fulltext import text_search, tsquery, word_frequencies  # noqa: E402
from database import worker as worker_db  # noqa: E402
from database.worker import WorkerDbError  # noqa: E402
from services.translate.sql_rewriter import SqlRewriteService, build_count_sql, build_page_sql  # noqa: E402
from services.fulltext.ranking import RankQuery  # noqa: E402

SERVICE = SqlRewriteService()
BASE = (
    "SELECT {{COLS}} FROM bids_datasets d "
    "LEFT JOIN bids_objects o ON o.dataset_id = d.id AND o.subject IS NOT NULL "
)


@pytest.fixture(autouse=True)
def _no_word_counts():
    word_frequencies.set_frequency_lookup(None)
    yield
    word_frequencies.set_frequency_lookup(None)


# ── Terms and placeholders ────────────────────────────────────────────────────

def test_split_words_keeps_compounds_and_drops_noise() -> None:
    assert text_terms.split_words("Resting-state fMRI of the brain") == [
        ["resting", "state"], ["fmri"], ["brain"],
    ]
    assert text_terms.split_words("Parkinson's") == [["parkinson"]]
    assert text_terms.split_words("Alzheimer’s disease") == [["alzheimer"], ["disease"]]
    assert text_terms.split_words("naïve  café") == [["naive"], ["cafe"]]
    assert text_terms.split_words("'; DROP TABLE x --") == [["drop"], ["table"], ["x"]]
    assert text_terms.split_words("???") == []


def test_placeholder_round_trip_uses_a_restricted_alphabet() -> None:
    macro = text_terms.format_text_match(["N-Back", "Working Memory", "n-back"], "short")
    assert macro == "text_match('n-back | working memory', 'short')"
    assert text_terms.format_text_match(["alcohol"]) == "text_match('alcohol')"
    assert text_terms.format_text_match(["", "??"]) is None
    assert re.fullmatch(r"text_match\('[a-z0-9 |-]+'(, '[a-z]+')?\)", macro)
    assert text_terms.parse_alternatives("n-back | working memory") == [
        [["n", "back"]], [["working"], ["memory"]],
    ]
    with pytest.raises(ValueError):
        text_terms.format_text_match(["x"], "everything")


def test_an_unknown_term_is_searched_with_its_written_out_forms() -> None:
    # "ALL" alone is the stop word "all": PostgreSQL drops it, and
    # to_tsquery('english', 'all') matched no dataset.
    assert text_terms.unknown_term_alternatives("ALL") == [
        "acute lymphoblastic leukemia", "acute lymphoblastic leukaemia"]
    assert text_terms.unknown_term_alternatives("DoC") == ["DoC", "disorders of consciousness"]
    # In small letters it is the word, and nothing is left to search.
    assert text_terms.unknown_term_alternatives("all") == []
    assert text_terms.unknown_term_alternatives("bipolar syndrome") == ["bipolar syndrome"]


def test_task_text_fallback_drops_query_scaffolding_but_keeps_the_construct() -> None:
    assert text_terms.format_task_text_match(["assessments related to memory"]) == \
        "text_match('memory', 'short')"
    assert text_terms.format_task_text_match(["decision making tasks"]) == \
        "text_match('decision making', 'short')"
    assert text_terms.format_task_text_match(["music perception paradigm"]) == \
        "text_match('music perception', 'short')"
    assert text_terms.format_task_text_match(["task assessments"]) is None


def test_task_text_fallback_requires_every_word_of_the_phrase() -> None:
    for phrase, words in (("working memory", ("working", "memory")),
                          ("face perception", ("face", "perception")),
                          ("cognitive control", ("cognitive", "control"))):
        macro = text_terms.format_task_text_match([phrase])
        sql = text_search.expand_text_search(f"SELECT 1 FROM bids_datasets d WHERE {macro}").sql
        assert f"{words[0]}:AB & {words[1]}:AB" in sql, (phrase, sql)


def test_task_text_fallback_skips_short_lone_words() -> None:
    # Substring search: "rest" is in "interest", "pain" in "Spain".
    assert text_terms.format_task_text_match(["rest"]) is None
    assert text_terms.format_task_text_match(["pain tasks"]) is None
    assert text_terms.format_task_text_match(["n-back"]) == "text_match('n-back', 'short')"
    assert text_terms.format_task_text_match(["stroop task"]) == "text_match('stroop', 'short')"


# (name, synonym type): 0 outdated, 1 exact, 2 abbreviation, 4 narrower (SYNONYM_TYPES.md).
_VOCABULARY = {
    "epilepsy": [("epilepsy", 1), ("seizures", 1), ("epileptic", 1),
                 ("epileptic patients", 1), ("TLE", 4), ("refractory epilepsy", 4)],
    "focal_cortical_dysplasia": [("focal cortical dysplasia", 1), ("FCD", 2)],
    "parkinsons_disease": [("Parkinson's disease", 1), ("PD", 2), ("PD patients", 1),
                           ("Parkinson", 1), ("paralysis agitans", 0)],
    "alzheimers_disease": [("Alzheimer's disease", 1), ("ad", 2), ("load", 4),
                           ("alzheimers dementia", 1)],
    "healthy_control": [("healthy control (standard)", 1), ("normal subjects", 1)],
}


def _lookup(code):
    return _VOCABULARY.get(code, [])


def test_diagnosis_alternatives_add_synonyms_the_stemmer_misses() -> None:
    found = text_terms.diagnosis_alternatives(
        {"epilepsy": ["epilepsy", "focal_cortical_dysplasia"]}, lookup=_lookup
    )
    # "refractory epilepsy" is covered by "epilepsy"; "epileptic patients" by
    # "epileptic"; "TLE" is too short to search documents for.
    assert found == ["epilepsy", "seizures", "epileptic", "focal-cortical-dysplasia"] or \
        found == ["epilepsy", "seizures", "epileptic", "focal cortical dysplasia"]


def test_diagnosis_alternatives_shorten_only_to_listed_forms() -> None:
    found = text_terms.diagnosis_alternatives(
        {"Parkinson's disease": ["parkinsons_disease"], "AD": ["alzheimers_disease"]},
        lookup=_lookup,
    )
    # "parkinson" is a listed synonym; Alzheimer's has none, so its label stays
    # whole. "PD" is also proton density; "load" would match 'cognitive load'.
    assert found == ["parkinson", "paralysis agitans", "alzheimer disease", "alzheimers dementia"]

    assert text_terms.diagnosis_alternatives(
        {"healthy controls": ["healthy_control"]}, lookup=_lookup
    ) == ["healthy controls", "healthy control"]


def test_synonyms_keep_their_generic_words() -> None:
    vocabulary = {"dyslexia": [("dyslexia", 1), ("reading disorder", 1),
                               ("dyslexic disorder", 1)],
                  "ocd": [("obsessive-compulsive disorder", 1), ("OC disorder", 1),
                          ("compulsive disorder", 1)]}
    found = text_terms.diagnosis_alternatives({"dyslexia": ["dyslexia"]}, lookup=vocabulary.get)
    # "reading" alone would match every reading study.
    assert found == ["dyslexia", "reading disorder", "dyslexic disorder"]
    found = text_terms.diagnosis_alternatives({"OCD": ["ocd"]}, lookup=vocabulary.get)
    # "disorder" does not make "oc" long enough to search for; "compulsive
    # disorder" covers the label.
    assert found == ["ocd", "compulsive disorder"]


def test_diagnosis_alternatives_work_without_a_vocabulary() -> None:
    assert text_terms.diagnosis_alternatives(
        {"long covid": ["unknown_code"]}, lookup=lambda code: []
    ) == ["long covid"]


# ── tsquery building ──────────────────────────────────────────────────────────

def test_filter_query_scopes_by_weight_label() -> None:
    terms = text_terms.parse_alternatives("epilepsy | seizure disorder")
    assert tsquery.build_filter_tsquery(terms, "short") == "epilepsy:AB | (seizure:AB & disorder:AB)"
    assert tsquery.build_filter_tsquery(terms, "all") == "epilepsy | (seizure & disorder)"
    # Ranking always looks at every field.
    assert tsquery.build_rank_tsquery(terms, "short") == "epilepsy | (seizure & disorder)"


def test_hyphenated_words_must_be_adjacent() -> None:
    terms = text_terms.parse_alternatives("resting-state fmri")
    assert tsquery.build_filter_tsquery(terms, "all") == "(resting <-> state) & fmri"


def test_loose_term_keeps_its_rarest_words_while_enough_datasets_match() -> None:
    terms = text_terms.parse_alternatives("virtual reality navigation")
    # No frequencies: the longest word, as the ILIKE search did.
    assert tsquery.build_filter_tsquery(terms, "loose") == "navigation"

    word_counts = {"virtual": 40, "reality": 13, "navigation": 60}
    combined_counts = {"reality & virtual & navigation": 2, "reality & virtual": 9}
    asked = []

    def lookup(queries):
        asked.append(queries)
        return [word_counts.get(q, combined_counts.get(q, 0)) for q in queries]

    word_frequencies.set_frequency_lookup(lookup)
    assert tsquery.build_filter_tsquery(terms, "loose") == "reality & virtual"
    assert asked == [["virtual", "reality", "navigation"],
                     ["reality & virtual & navigation", "reality & virtual"]]
    # Every word ranks.
    assert tsquery.build_rank_tsquery(terms, "loose") == "virtual | reality | navigation"

    # Too rare together: the rarest word alone.
    combined_counts.update({"reality & virtual": 1})
    assert tsquery.build_filter_tsquery(terms, "loose") == "reality"


def test_loose_term_survives_a_failing_or_empty_lookup() -> None:
    terms = text_terms.parse_alternatives("complex motor task")

    def broken(queries):
        raise WorkerDbError("database gone")

    word_frequencies.set_frequency_lookup(broken)
    assert tsquery.build_filter_tsquery(terms, "loose") == "complex"
    word_frequencies.set_frequency_lookup(lambda queries: None)
    assert tsquery.build_filter_tsquery(terms, "loose") == "complex"
    # A word no dataset contains: every word is required, so nothing matches
    # ("sickle cell disease" must not become a search for "cell").
    word_frequencies.set_frequency_lookup(
        lambda queries: [0, 40, 900] if len(queries) == 3 else [2]
    )
    assert tsquery.build_filter_tsquery(terms, "loose") == "complex & motor & task"


class _CannedWorkerDb(worker_db.WorkerDb):
    """Answers every call with the next canned result, recording the SQL."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.statements = []

    def _connect_and_run(self, fn, timeout):
        answer = self.answers.pop(0)
        statements = self.statements

        class Connection:
            async def execute(self, statement, params):
                statements.append((str(statement), params))
                return [(count,) for count in answer]

        return asyncio.run(fn(Connection()))


@pytest.fixture
def canned_db():
    def install(*answers):
        db = _CannedWorkerDb(answers)
        worker_db.install(db)
        word_frequencies.reset_frequency_lookup()
        return db
    yield install
    worker_db.reset()
    word_frequencies.set_frequency_lookup(None)


def test_by_default_counts_come_from_the_worker_db(canned_db) -> None:
    db = canned_db([900, 40], [12])
    terms = text_terms.parse_alternatives("eye tracking")
    assert tsquery.build_filter_tsquery(terms, "loose") == "tracking & eye"
    assert [params["queries"] for _, params in db.statements] == [["eye", "tracking"],
                                                                  ["tracking & eye"]]


def test_counts_asked_on_the_event_loop_are_a_bug_not_skipped() -> None:
    """Counts are looked up only in the translation's worker thread; a call on
    the event loop would block it, and is raised so it gets fixed."""
    word_frequencies.reset_frequency_lookup()
    try:
        async def on_loop():
            return word_frequencies._lookup_counts(["alcohol"])

        with pytest.raises(worker_db.OnEventLoopError):
            asyncio.run(on_loop())
    finally:
        word_frequencies.set_frequency_lookup(None)


# ── Expansion ─────────────────────────────────────────────────────────────────

def test_expand_replaces_placeholders_and_collects_the_rank_query() -> None:
    sql = (
        BASE + "WHERE (EXISTS (SELECT 1 FROM bids_participants p2 WHERE p2.dataset_id = d.id "
        "AND p2.diagnosis IN ('epilepsy')) OR TEXT_MATCH('epilepsy | epileptic', 'short')) "
        "AND text_match('alcohol') GROUP BY d.id"
    )
    expanded = text_search.expand_text_search(sql)
    assert "text_match" not in expanded.sql.lower()
    assert "d.search_tsv @@ to_tsquery('bidseye_english', 'epilepsy:AB | epileptic:AB')" in expanded.sql
    assert "d.search_tsv @@ to_tsquery('bidseye_english', 'alcohol')" in expanded.sql
    assert expanded.rank_query == RankQuery("(epilepsy | epileptic) | alcohol")


def test_negated_and_unsearchable_placeholders() -> None:
    expanded = text_search.expand_text_search(
        BASE + "WHERE NOT text_match('control') AND text_match('??') GROUP BY d.id"
    )
    assert "NOT d.search_tsv @@ to_tsquery('bidseye_english', 'control')" in expanded.sql
    assert "AND FALSE" in expanded.sql
    # What the user excluded must not pull datasets up.
    assert expanded.rank_query is None


def test_expand_uses_the_dataset_alias_of_the_query() -> None:
    expanded = text_search.expand_text_search(
        "SELECT ds.id FROM bids_datasets AS ds WHERE text_match('pain')"
    )
    assert "ds.search_tsv @@" in expanded.sql


def test_title_search_stays_ilike_but_ranks_on_the_name() -> None:
    expanded = text_search.expand_text_search(BASE + "WHERE d.name ILIKE '%Stroop%' GROUP BY d.id")
    assert "d.name ILIKE '%Stroop%'" in expanded.sql
    assert expanded.rank_query == RankQuery("stroop:A")


def test_stray_ilike_on_long_text_becomes_full_text_search() -> None:
    expanded = text_search.expand_text_search(
        BASE + "WHERE d.description_text ILIKE '%bipolar%' OR d.readme_text ILIKE '%7 Tesla%' "
        "OR d.readme_text NOT ILIKE '%pilot%' OR d.readme_text ILIKE '%doi.org%' "
        "OR d.license ILIKE '%CC0%' GROUP BY d.id"
    )
    assert "to_tsquery('bidseye_english', 'bipolar:AB')" in expanded.sql
    assert "to_tsquery('bidseye_english', '7 & tesla')" in expanded.sql
    assert "NOT d.search_tsv @@ to_tsquery('bidseye_english', 'pilot')" in expanded.sql
    # URL fragments and short fields keep substring search.
    assert "d.readme_text ILIKE '%doi.org%'" in expanded.sql
    assert "d.license ILIKE '%CC0%'" in expanded.sql


def test_rewriter_expands_and_returns_the_rank_query() -> None:
    rewritten = SERVICE.rewrite_generated_sql(
        BASE + "WHERE text_match('ketamine') GROUP BY d.id", "datasets mentioning ketamine"
    )
    assert "search_tsv @@" in rewritten.sql
    assert rewritten.params == {}
    assert rewritten.rank_query == RankQuery("ketamine")


def test_vocabulary_miss_filter_is_added_once_and_keeps_or_groups_intact() -> None:
    augmented = (
        "[VOCABULARY MISS — these terms are not in the known concept vocabulary: scan: "
        "'eye tracking'. For free-text search use: text_match('eye tracking', 'loose')]"
    )
    raw = BASE + "WHERE d.license ILIKE '%CC0%' OR d.doi IS NOT NULL GROUP BY d.id"
    rewritten = SERVICE.rewrite_generated_sql(raw, augmented)
    filter_sql = "d.search_tsv @@ to_tsquery('bidseye_english', 'tracking')"
    assert filter_sql.lower() in rewritten.sql.lower()
    if sql_rewriter.parse_one is not None:
        # The old filter is parenthesised, so its OR cannot bypass the new one.
        assert re.search(r"@@ TO_TSQUERY\('bidseye_english', 'tracking'\)\) AND \(", rewritten.sql, re.I)
    assert rewritten.rank_query == RankQuery("eye | tracking")

    copied = BASE + "WHERE TEXT_MATCH('eye tracking', 'loose') GROUP BY d.id"
    again = SERVICE.rewrite_generated_sql(copied, augmented)
    # Once: (both words OR the core), as a loose term that lost a word is written.
    assert again.sql.lower().count("'eye & tracking'") == 1
    assert again.sql.lower().count("search_tsv @@") == 2


def test_page_sql_orders_by_structured_score_plus_text_rank() -> None:
    base = SERVICE.rewrite_generated_sql(
        BASE + "WHERE text_match('epilepsy', 'short') GROUP BY d.id", "epilepsy"
    )
    page_sql, params = build_page_sql(
        base.sql,
        scored_filters=[{"field": "diagnosis", "code": "epilepsy", "score": 0.9}],
        apply_relevance=True, limit=20, offset=0, rank_query=base.rank_query,
    )
    assert "matched_codes" in page_sql and "TS_RANK_CD" in page_sql.upper()
    assert re.search(r"relevance_score \+ ranked\.text_rank DESC", page_sql)
    assert params == {"_limit": 20, "_offset": 0}

    # Text terms alone are enough to rank.
    text_only, _ = build_page_sql(base.sql, [], True, 20, 0, rank_query=RankQuery("epilepsy"))
    assert "matched_codes" not in text_only and "text_rank" in text_only

    # The user asked for an order: nothing is layered on top.
    plain, _ = build_page_sql(base.sql, [], False, 20, 0, rank_query=RankQuery("epilepsy"))
    assert "text_rank" not in plain

    # A query this module did not build is never inlined: it cannot become a RankQuery.
    with pytest.raises(ValueError):
        RankQuery("x'); DROP TABLE users; --")


def test_generated_sql_survives_the_sqlglot_round_trip() -> None:
    """Run this when the sqlglot pin in constraints.txt changes.

    sqlglot 30.x renders a `:name` bind as `%(name)s`, which SQLAlchemy does not
    bind. Text queries are therefore inlined; only LIMIT/OFFSET are bound, and
    they are added after the last sqlglot pass.
    """
    base = SERVICE.rewrite_generated_sql(
        BASE + "WHERE text_match('resting-state | n-back', 'short') GROUP BY d.id", "q"
    )
    page_sql, _ = build_page_sql(base.sql, [], True, 20, 0, rank_query=base.rank_query)
    for sql in (build_count_sql(base.sql), page_sql):
        assert "%(" not in sql
        assert "(resting:AB <-> state:AB) | (n:AB <-> back:AB)" in sql
    assert ":_limit" in page_sql and ":_offset" in page_sql


# ── Augmented question (what the SQL model is given to copy) ──────────────────

def test_augmented_question_hands_the_model_text_match_placeholders(monkeypatch) -> None:
    import preprocess

    monkeypatch.setattr(text_terms, "_lookup_strings", _lookup)
    plan = preprocess.QueryPlan(
        natural_language_summary="Bilingual epilepsy datasets with eye tracking",
        description_search="bilingual",
    )
    resolved = [preprocess.ResolvedTerms(
        field=preprocess.RAGField.DIAGNOSIS, term_to_codes={"epilepsy": ["epilepsy"]}
    )]
    question = preprocess._build_augmented_question(
        plan, resolved, unresolved_terms={"scan": ["eye tracking"]}
    )
    assert (
        "diagnosis: (EXISTS (SELECT 1 FROM bids_participants p2 WHERE p2.dataset_id = d.id "
        "AND p2.diagnosis IN ('epilepsy')) OR text_match('epilepsy | seizures | epileptic', 'short'))"
    ) in question
    assert "dataset text: text_match('bilingual')" in question
    assert "For free-text search use: text_match('eye tracking', 'loose')]" in question
    assert "ILIKE '%" not in question


def test_unresolved_term_alone_still_gets_its_text_filter() -> None:
    import preprocess

    plan = preprocess.QueryPlan(natural_language_summary="Datasets with eye tracking")
    question = preprocess._build_augmented_question(plan, [], unresolved_terms={"scan": ["eye tracking"]})
    assert "text_match('eye tracking', 'loose')" in question
    rewritten = SERVICE.rewrite_generated_sql(BASE + "GROUP BY d.id", question)
    assert "search_tsv @@" in rewritten.sql


def test_resolved_task_filter_keeps_a_readme_text_fallback(monkeypatch) -> None:
    import preprocess

    plan = preprocess.QueryPlan(
        natural_language_summary="Assessments related to memory",
    )
    resolved = [preprocess.ResolvedTerms(
        field=preprocess.RAGField.TASK,
        term_to_codes={"assessments related to memory": ["memory_task"]},
    )]
    question = preprocess._build_augmented_question(plan, resolved)
    assert (
        'scan "assessments related to memory": '
        "(EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id "
        "AND o2.task = 'memory_task') OR text_match('memory', 'short'))"
    ) in question
    assert "bids_objects o2" in question


# ── Capability detection and the search vector ──────────────────────────────────────────────

def test_the_search_vector_has_the_weights_the_ranking_assumes() -> None:
    from remote import openneuro_metadata as meta

    # Name A, short fields B, LLM profile C, README D.
    assert re.findall(r"'([ABCD])'\)", meta.SEARCH_VECTOR_EXPRESSION) == ["A", "B", "C", "D"]
    assert meta.SEARCH_VECTOR_EXPRESSION.count("translate(") == 4
    assert "llm_conditions" in meta.SEARCH_VECTOR_EXPRESSION.split("'B')")[0]


def test_a_bug_in_a_frequency_lookup_is_raised() -> None:
    terms = text_terms.parse_alternatives("complex motor task")

    def buggy(queries):
        raise TypeError("a bug")

    word_frequencies.set_frequency_lookup(buggy)
    try:
        with pytest.raises(TypeError):
            tsquery.build_filter_tsquery(terms, "loose")
    finally:
        word_frequencies.set_frequency_lookup(None)
