"""The SQL each source module writes (services/sources/)."""

from services.sources import dataset_columns, dataset_text, file_metadata, papers, participants, search_index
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
        "EXISTS(SELECT 1 FROM bids_participants AS uk WHERE uk.dataset_id = d.id AND uk.sex IS NOT NULL)")
    assert dataset_columns.recorded("d", "age_min", "age_max") == "d.age_min IS NOT NULL OR d.age_max IS NOT NULL"
    assert file_metadata.key_recorded("d", "Manufacturer").endswith(
        "AND NULLIF(TRIM(uk.other_entities ->> 'Manufacturer'), '') IS NOT NULL)")


def test_datasets_with_files_is_one_with_query_per_lookup():
    first = file_metadata.datasets_with_files("o", ["o.datatype = 'func'"])
    again = file_metadata.datasets_with_files("o", ["o.datatype = 'func'"])
    assert first == again and first.cte is not None
    assert first.select == f"SELECT dataset_id FROM {first.cte[0]}"
    assert first.cte[1] == "SELECT DISTINCT o.dataset_id FROM bids_objects AS o WHERE (o.datatype = 'func')"
