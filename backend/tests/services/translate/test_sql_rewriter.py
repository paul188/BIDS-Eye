from __future__ import annotations

import pytest

from services.translate.sql_rewriter import FALLBACK_SQL, SqlRewriteService, build_count_sql, build_page_sql
from services.fulltext.ranking import RankQuery


SERVICE = SqlRewriteService()


def test_extract_sql_pulls_sql_from_fenced_response() -> None:
    raw = "Here you go:\n```sql\nSELECT 1\n```"
    assert SERVICE.extract_sql(raw) == "SELECT 1"


def test_rewrite_generated_sql_replaces_projection_in_plain_select() -> None:
    raw_sql = (
        "SELECT {{COLS}}\n"
        "FROM bids_datasets d\n"
        "LEFT JOIN bids_objects o ON o.dataset_id = d.id AND o.subject IS NOT NULL\n"
        "GROUP BY d.id"
    )

    rewritten = SERVICE.rewrite_generated_sql(raw_sql, "Show me datasets")

    assert "{{COLS}}" not in rewritten.sql
    assert "COUNT(DISTINCT o.subject) AS subject_count" in rewritten.sql
    assert rewritten.params == {}


def test_rewrite_generated_sql_handles_cte_and_nested_selects() -> None:
    raw_sql = (
        "WITH base AS (SELECT 1 AS n)\n"
        "SELECT {{COLS}}\n"
        "FROM (\n"
        "  SELECT * FROM base\n"
        ") inner_query\n"
        "LEFT JOIN bids_objects o ON o.dataset_id = inner_query.n AND o.subject IS NOT NULL\n"
        "GROUP BY inner_query.n"
    )

    rewritten = SERVICE.rewrite_generated_sql(raw_sql, "Show me datasets")

    assert rewritten.sql.startswith("WITH base AS")
    assert "COUNT(DISTINCT o.subject) AS subject_count" in rewritten.sql
    assert "inner_query" in rewritten.sql


def test_rewrite_generated_sql_strips_bad_outer_filters_and_adds_vocab_miss_clause() -> None:
    raw_sql = (
        "SELECT {{COLS}}\n"
        "FROM bids_datasets d\n"
        "LEFT JOIN bids_objects o ON o.dataset_id = d.id AND o.subject IS NOT NULL\n"
        "WHERE o.task = 'complex_motor_task' AND d.dataset_type = 'raw'\n"
        "GROUP BY d.id"
    )
    augmented_question = (
        "[VOCABULARY MISS] task term not resolved. For free-text search use: "
        "text_match('alcohol', 'loose')]"
    )

    rewritten = SERVICE.rewrite_generated_sql(raw_sql, augmented_question)

    assert "o.task = 'complex_motor_task'" not in rewritten.sql
    assert "text_match" not in rewritten.sql.lower()
    assert "d.search_tsv @@ to_tsquery('bidseye_english', 'alcohol')" in rewritten.sql
    assert "d.dataset_type = 'raw'" in rewritten.sql
    assert rewritten.params == {}
    assert rewritten.rank_query == RankQuery("alcohol")


def test_build_count_and_page_sql_wrap_base_query() -> None:
    base_sql = SERVICE.rewrite_generated_sql(
        "SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id AND o.subject IS NOT NULL GROUP BY d.id",
        "Show me datasets",
    ).sql

    assert build_count_sql(base_sql).startswith("SELECT COUNT(*) FROM (")

    page_sql, params = build_page_sql(
        base_sql,
        scored_filters=[{"field": "task", "code": "resting_state", "score": 0.87}],
        apply_relevance=True,
        limit=20,
        offset=40,
    )

    assert "relevance_score" in page_sql
    assert "matched_codes" in page_sql
    assert params == {"_limit": 20, "_offset": 40}


def test_fallback_sql_remains_available() -> None:
    assert "LIMIT 200" in FALLBACK_SQL



def test_extract_sql_drops_a_trailing_closing_tag() -> None:
    """The prompt ends with "[SQL]"; Gemini then often answers SQL + "[/SQL]"."""
    sql = "SELECT {{COLS}} FROM bids_datasets d\n\nWHERE d.license = 'CC0'\nGROUP BY d.id"
    for raw in (
        sql + "[/SQL]",
        sql + "\n[/SQL]\nThis query finds CC0 datasets.",
        "[SQL]\n" + sql + "\n```",
        "```sql\n" + sql + "\n[/SQL]\n```",
    ):
        assert SERVICE.extract_sql(raw) == sql, raw
    # No marker: prose after a blank line is still dropped.
    assert SERVICE.extract_sql("SELECT 1\n\nThis returns one.") == "SELECT 1"


def test_number_casts_of_json_values_cannot_crash_the_query() -> None:
    """'7 Tesla': one sidecar value like 'n/a' used to fail the whole query."""
    from services.translate import sql_rewriter

    if sql_rewriter.parse_one is None:
        return
    raw_sql = (
        "SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id "
        "AND o.subject IS NOT NULL WHERE EXISTS (SELECT 1 FROM bids_objects bo WHERE "
        "bo.dataset_id = d.id AND CAST((bo.other_entities ->> 'MagneticFieldStrength') AS DOUBLE PRECISION) "
        "BETWEEN 6.5 AND 7.5) AND EXISTS (SELECT 1 FROM bids_participants p WHERE "
        "p.dataset_id = d.id AND (p.extra->>'bmi')::numeric > 30) GROUP BY d.id"
    )
    sql = SERVICE.rewrite_generated_sql(raw_sql, "7 Tesla datasets").sql
    assert sql.count("CASE WHEN") == 2
    assert "~ '^[[:space:]]*[-+]?" in sql
    assert "THEN CAST((bo.other_entities ->> 'MagneticFieldStrength') AS DOUBLE PRECISION) END" in sql
    assert "THEN CAST((p.extra ->> 'bmi') AS DECIMAL) END" in sql


def test_already_guarded_and_non_number_casts_are_left_alone() -> None:
    from services.translate import sql_rewriter

    if sql_rewriter.parse_one is None:
        return
    guarded = (
        "SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id "
        "AND o.subject IS NOT NULL WHERE EXISTS (SELECT 1 FROM bids_objects bo WHERE bo.dataset_id = d.id "
        "AND CASE WHEN (bo.other_entities->>'EchoTime') ~ '^[0-9.]+$' "
        "THEN (bo.other_entities->>'EchoTime')::float > 0.03 ELSE FALSE END "
        "AND (bo.other_entities->>'Manufacturer')::text = 'Siemens') GROUP BY d.id"
    )
    sql = SERVICE.rewrite_generated_sql(guarded, "q").sql
    assert sql.count("CASE WHEN") == 1


def _outer_order(page_sql: str) -> str:
    """The ORDER BY of the page query itself (after the last subquery)."""
    tail = page_sql[page_sql.rfind(") AS page_result") + len(") AS page_result"):]
    return tail.split("LIMIT")[0]


def test_every_page_ends_its_order_with_the_dataset_id() -> None:
    """LIMIT/OFFSET over a tied or unordered result can repeat or skip rows."""
    base_sql = SERVICE.rewrite_generated_sql(
        "SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id "
        "AND o.subject IS NOT NULL WHERE d.license = 'CC0' GROUP BY d.id",
        "CC0 datasets",
    ).sql
    ranked, _ = build_page_sql(
        base_sql,
        scored_filters=[{"field": "task", "code": "resting_state", "score": 1.0}],
        apply_relevance=True, limit=20, offset=20,
    )
    assert _outer_order(ranked).strip().endswith("page_result.id")
    assert "page_result.relevance_score + page_result.text_rank DESC" in _outer_order(ranked)

    unranked, _ = build_page_sql(base_sql, [], True, 20, 20)
    assert _outer_order(unranked).strip() == (
        "ORDER BY page_result.subject_count DESC NULLS LAST, page_result.id"
    )


def test_a_requested_order_is_kept_on_the_page() -> None:
    base_sql = SERVICE.rewrite_generated_sql(
        "SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id "
        "AND o.subject IS NOT NULL GROUP BY d.id ORDER BY d.size_bytes DESC LIMIT 10",
        "the ten largest datasets",
    ).sql
    page_sql, _ = build_page_sql(base_sql, [], False, 20, 0)
    assert "ORDER BY" not in _outer_order(page_sql)
    # Datasets of the same size keep one order on every page.
    assert "ORDER BY d.size_bytes DESC, id" in " ".join(page_sql.split())


_UNIFIED = ("COALESCE(bo.other_entities ->> 'ManufacturersModelName', "
            "bo.other_entities ->> 'ManufacturerModelName')")


@pytest.mark.parametrize("key", ["ManufacturersModelName", "ManufacturerModelName"])
def test_the_scanner_model_is_read_under_both_sidecar_keys(key: str) -> None:
    """BIDS names it ManufacturersModelName, a few datasets write the DICOM
    ManufacturerModelName: whichever the model writes, both are searched."""
    raw_sql = ("SELECT d.id FROM bids_datasets d WHERE EXISTS (SELECT 1 FROM bids_objects bo "
               f"WHERE bo.dataset_id = d.id AND bo.other_entities->>'{key}' ILIKE '%Prisma%')")
    sql = SERVICE.rewrite_generated_sql(raw_sql, "Prisma scanner").sql
    assert f"{_UNIFIED} ILIKE '%Prisma%'" in sql
    assert sql.count("ModelName") == 2


def test_the_unified_scanner_model_and_other_keys_are_left_alone() -> None:
    raw_sql = ("SELECT d.id FROM bids_datasets d WHERE EXISTS (SELECT 1 FROM bids_objects bo "
               f"WHERE bo.dataset_id = d.id AND {_UNIFIED} ILIKE '%Skyra%' "
               "AND bo.other_entities ->> 'Manufacturer' ILIKE '%Siemens%')")
    once = SERVICE._unify_scanner_model_key(raw_sql)
    assert SERVICE._unify_scanner_model_key(once) == once
    assert once.count("ModelName") == 2
    assert "bo.other_entities ->> 'Manufacturer' ILIKE" in once


def test_a_condition_is_anded_onto_every_branch_of_a_union() -> None:
    service = SqlRewriteService()
    sql = ("SELECT d.id FROM bids_datasets d WHERE d.name = 'a' OR d.name = 'b' "
           "UNION SELECT d.id FROM bids_datasets d")
    out = service._and_into_where(sql, "d.n_subjects >= 10")
    assert out.count("d.n_subjects >= 10") == 2
    # The old filter keeps its OR inside brackets.
    assert "(d.name = 'a' OR d.name = 'b')" in out


def test_a_condition_is_not_added_to_sql_that_cannot_be_parsed() -> None:
    # The guard refuses such SQL; the old string edit put the condition in
    # front of the filter without brackets.
    sql = "SELECT d.id FROM bids_datasets d WHERE EXISTS (TABLE users)"
    assert SqlRewriteService()._and_into_where(sql, "d.n_subjects >= 10") == sql


def test_vocab_miss_naming_a_pipeline_is_not_added_next_to_its_derivatives_lookup() -> None:
    """Gold request qx06 ("datasets with MRIQC derivatives"): the compiler looks the
    pipeline up in bids_derivatives; ANDing the README text back in kept 53 of 633."""
    raw_sql = (
        "SELECT {{COLS}}\n"
        "FROM bids_datasets d\n"
        "LEFT JOIN bids_objects o ON o.dataset_id = d.id AND o.subject IS NOT NULL\n"
        "WHERE EXISTS (SELECT 1 FROM bids_derivatives dv WHERE dv.dataset_id = d.id "
        "AND dv.pipeline IN ('mriqc'))\n"
        "GROUP BY d.id"
    )
    augmented_question = (
        "[VOCABULARY MISS — these terms are not in the known concept vocabulary: "
        "scan: 'MRIQC derivatives'. Do NOT filter bids_participants.diagnosis or "
        "bids_objects.task/datatype/suffix for these terms — those columns store canonical "
        "codes, not free text. For free-text search use: text_match('mriqc derivatives', 'loose')]"
    )

    rewritten = SERVICE.rewrite_generated_sql(raw_sql, augmented_question)

    assert "dv.pipeline IN ('mriqc')" in rewritten.sql
    assert "to_tsquery" not in rewritten.sql.lower()


@pytest.mark.parametrize("copied", ["", " AND text_match('vestibular', 'loose')"])
def test_a_vocab_miss_term_with_other_words_is_one_search(copied) -> None:
    """The hint writes a term with other words as (text_match(term) OR
    text_match(other words)). Its other words are never ANDed in on their own:
    for qx06 that kept 36 of 633 MRIQC datasets (replay, 2026-12-02)."""
    hint_mriqc = ("(text_match('mriqc derivatives', 'loose') OR "
                  "text_match('mriqc outputs | mriqc reports', 'also'))")
    lookup = ("SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o "
              "ON o.dataset_id = d.id AND o.subject IS NOT NULL "
              "WHERE EXISTS (SELECT 1 FROM bids_derivatives dv WHERE dv.dataset_id = d.id "
              "AND dv.pipeline IN ('mriqc'))" + copied + " GROUP BY d.id")
    augmented = ("[VOCABULARY MISS — these terms are not in the known concept vocabulary: "
                 "scan: 'MRIQC derivatives', 'vestibular'. Do NOT filter. For free-text search use: "
                 + hint_mriqc + " AND (text_match('vestibular', 'loose') OR text_match('caloric', 'also'))]")
    rewritten = SERVICE.rewrite_generated_sql(lookup, augmented).sql.lower()
    assert "outputs" not in rewritten          # the pipeline is looked up: no text for it
    assert "vestibular" in rewritten           # copied, or added with its other words
    assert ("caloric" in rewritten) == (copied == "")


def test_vocab_miss_naming_a_pipeline_is_added_without_a_derivatives_lookup() -> None:
    raw_sql = (
        "SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o "
        "ON o.dataset_id = d.id AND o.subject IS NOT NULL GROUP BY d.id"
    )
    augmented_question = (
        "[VOCABULARY MISS — these terms are not in the known concept vocabulary: "
        "scan: 'MRIQC derivatives'. Do NOT filter. For free-text search use: "
        "text_match('mriqc derivatives', 'loose')]"
    )

    rewritten = SERVICE.rewrite_generated_sql(raw_sql, augmented_question)

    assert "to_tsquery('bidseye_english', 'mriqc" in rewritten.sql.lower()


# ── Executed SQL reads the precomputed per-dataset tables (_use_precomputed) ──

_FILES = ("SELECT d.id, d.name, COUNT(DISTINCT o.subject) AS subject_count FROM bids_datasets AS d "
          "LEFT JOIN bids_objects AS o ON o.dataset_id = d.id AND NOT o.subject IS NULL ")
_FMRI = ("EXISTS(SELECT 1 FROM bids_objects AS o2 WHERE o2.dataset_id = d.id "
         "AND (o2.datatype = 'functional_mri' OR o2.suffix = 'fmri_bold'))")


def test_filter_and_subject_count_leave_the_file_table() -> None:
    out = SERVICE._use_precomputed(_FILES + "WHERE " + _FMRI + " GROUP BY d.id HAVING COUNT(DISTINCT o.subject) >= 20")
    assert "FROM bids_dataset_facets AS o2" in out
    assert "LEFT JOIN" not in out and "GROUP BY" not in out and "HAVING" not in out
    # the stored number, with the live count only for a dataset not summarised yet
    assert out.count("COALESCE(d.n_subjects, (SELECT COUNT(DISTINCT sc.subject) FROM bids_objects AS sc") == 2
    assert ">= 20" in out


def test_sql_sqlglot_cannot_parse_runs_unchanged() -> None:
    broken = "SELECT d.id FROM bids_datasets AS d WHERE EXISTS(SELECT 1 FROM bids_objects AS o WHERE ("
    assert SERVICE._use_precomputed(broken) == broken


def test_the_join_stays_when_the_files_are_used_for_more() -> None:
    used = _FILES + "WHERE o.datatype = 'functional_mri' GROUP BY d.id"
    assert "LEFT JOIN bids_objects AS o" in SERVICE._use_precomputed(used)
    other_aggregate = ("SELECT d.id, COUNT(DISTINCT o.subject) AS subject_count, COUNT(DISTINCT o.session) AS n "
                       "FROM bids_datasets AS d LEFT JOIN bids_objects AS o ON o.dataset_id = d.id GROUP BY d.id")
    assert SERVICE._use_precomputed(other_aggregate) == other_aggregate


def test_grouping_stays_next_to_another_join() -> None:
    sql = ("SELECT d.id, COUNT(DISTINCT o.subject) AS subject_count FROM bids_datasets AS d "
           "LEFT JOIN bids_objects AS o ON o.dataset_id = d.id AND NOT o.subject IS NULL "
           "JOIN bids_dataset_papers AS dp ON dp.dataset_id = d.id GROUP BY d.id")
    out = SERVICE._use_precomputed(sql)
    assert "bids_objects AS o " not in out and "GROUP BY d.id" in out and "bids_dataset_papers" in out


def test_only_conditions_on_datatype_suffix_task_use_the_facets() -> None:
    sidecar = ("EXISTS(SELECT 1 FROM bids_objects AS o3 WHERE o3.dataset_id = d.id "
               "AND o3.other_entities ->> 'Manufacturer' = 'GE')")
    per_subject = ("d.id NOT IN (SELECT s.dataset_id FROM bids_objects AS s WHERE NOT s.subject IS NULL "
                   "GROUP BY s.dataset_id, s.subject HAVING COUNT(DISTINCT s.session) < 3)")
    listed = "d.id IN (SELECT x.dataset_id FROM bids_objects AS x WHERE x.task = 'rest')"
    out = SERVICE._use_precomputed(_FILES + f"WHERE {_FMRI} AND {sidecar} AND {per_subject} AND {listed} GROUP BY d.id")
    assert "FROM bids_dataset_facets AS o2" in out and "FROM bids_dataset_facets AS x" in out
    assert "FROM bids_objects AS o3" in out and "FROM bids_objects AS s" in out


def test_ranking_score_reads_the_facets() -> None:
    base = _FILES + "WHERE " + _FMRI + " GROUP BY d.id"
    page, _ = SERVICE.build_page_sql(base, [{"field": "task", "code": "rest", "score": 1.0}], True, 20, 0)
    assert "bids_dataset_facets AS mt" in page and "bids_objects AS mt" not in page
    assert "FROM bids_dataset_facets" in SERVICE.build_count_sql(base)
