"""The SQL each source module writes (services/sources/)."""

from services.sources import (dataset_columns, dataset_text, derivatives, file_metadata, papers, participants,
                              rows, search_index, sites)
from services.sources.dataset_text import Part


def test_dataset_text_reads_the_parts_asked_for():
    assert dataset_text.text("d") == ("(COALESCE(d.name, '') || ' ' || COALESCE(d.description_text, '') "
                                      "|| ' ' || COALESCE(d.readme_text, ''))")
    assert dataset_text.text("d", (Part.README,)) == "(COALESCE(d.readme_text, ''))"


def test_has_words_asks_the_index_first_then_the_text():
    sql = dataset_text.has_words("d", "infant | toddler", (Part.TITLE,))
    assert sql.startswith("(d.search_tsv @@ to_tsquery('english', 'infant | toddler') AND ")
    assert "TRANSLATE((COALESCE(d.name, '')), '/', ' ')" in sql
    assert "readme_text" not in sql


def test_a_pattern_of_whole_words():
    sql = dataset_text.matches_pattern("d", "women", "women", ignore_case=True, whole_words=True,
                                       not_before="'")
    assert sql.endswith(r"~* '(^|[^[:alnum:]_])women($|[^[:alnum:]_''])')")
    plain = dataset_text.matches_pattern("d", "7T", "7t")
    assert plain.endswith(" ~ '7T')")


def test_quotes_in_a_search_are_escaped():
    assert search_index.matches("d", "alzheimer's") == "d.search_tsv @@ to_tsquery('english', 'alzheimer''s')"


def test_word_forms_are_checked_on_the_exact_vector():
    assert search_index.matches_in_forms("d", "age", forms="ageing") == (
        "(d.search_tsv @@ to_tsquery('english', 'age') "
        "AND d.search_tsv_exact @@ to_tsquery('simple', 'ageing'))")


def test_only_in_papers_excludes_the_datasets_own_text():
    assert papers.only_in_papers("d", "sleep") == (
        "(d.search_tsv_papers @@ to_tsquery('english', 'sleep') "
        "AND NOT d.search_tsv @@ to_tsquery('english', 'sleep'))")


def test_recorded_in_rows_and_columns():
    assert participants.recorded("d", "sex") == (
        "EXISTS (SELECT 1 FROM bids_participants uk WHERE uk.dataset_id = d.id AND uk.sex IS NOT NULL)")
    assert dataset_columns.recorded("d", "age_min", "age_max") == "d.age_min IS NOT NULL OR d.age_max IS NOT NULL"
    assert file_metadata.key_recorded("d", "Manufacturer").endswith(
        "AND NULLIF(TRIM(uk.other_entities ->> 'Manufacturer'), '') IS NOT NULL)")


def test_datasets_with_files_is_one_with_query_per_lookup():
    first = file_metadata.datasets_with_files("o", ["o.datatype = 'func'"])
    again = file_metadata.datasets_with_files("o", ["o.datatype = 'func'"])
    assert first == again and first.cte is not None
    assert first.select == f"SELECT dataset_id FROM {first.cte[0]}"
    assert first.cte[1] == "SELECT DISTINCT o.dataset_id FROM bids_objects AS o WHERE (o.datatype = 'func')"


def test_rows_of_any_table_of_the_dataset():
    assert rows.exists("bids_derivatives", "dv", "d", "dv.pipeline = 'fmriprep'") == (
        "EXISTS (SELECT 1 FROM bids_derivatives dv WHERE dv.dataset_id = d.id AND dv.pipeline = 'fmriprep')")
    assert rows.value("bids_objects", "COUNT(*)", "o", "base") == (
        "(SELECT COUNT(*) FROM bids_objects o WHERE o.dataset_id = base.id)")
    assert derivatives.any_derivative("d") == "EXISTS (SELECT 1 FROM bids_derivatives dv WHERE dv.dataset_id = d.id)"


def test_counts_over_participants_and_files():
    assert participants.participant_count("d", "p.sex = 'female'", "p") == (
        "(SELECT COUNT(DISTINCT p.participant_id) FROM bids_participants p "
        "WHERE p.dataset_id = d.id AND p.sex = 'female')")
    assert file_metadata.subject_count("d", "o") == (
        "(SELECT COUNT(DISTINCT o.subject) FROM bids_objects o WHERE o.dataset_id = d.id AND o.subject IS NOT NULL)")
    assert file_metadata.sidecar_value("o.other_entities", ["A", "B"]) == (
        "COALESCE(o.other_entities ->> 'A', o.other_entities ->> 'B')")


def test_sites_and_papers():
    assert sites.at_place("d", "sp.city = 'Bonn'").endswith("WHERE s.dataset_id = d.id AND sp.city = 'Bonn')")
    assert papers.has_primary_paper("d") == (
        "EXISTS (SELECT 1 FROM bids_dataset_papers dp WHERE dp.dataset_id = d.id AND dp.role = 'primary')")
    assert papers.relation("d", "shown") == "d.paper_relation->>'shown'"
