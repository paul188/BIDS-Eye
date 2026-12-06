"""The SQL each source module writes (services/sources/)."""

from services.sources import (dataset_columns, dataset_text, derivatives, file_metadata, papers, participants,
                              query, rows, search_index, sites)
from services.sources.dataset_text import Match, Part
from services.sources.comparisons import RECORDED, AtLeast, Below, OneOf, compare_columns
from sqlglot import exp


def _tree(sql):
    """The parsed tree of *sql*, parentheses aside: equal trees are the same condition."""
    import sqlglot
    from sqlglot import exp
    tree = sqlglot.parse_one(sql, read="postgres")
    for paren in list(tree.find_all(exp.Paren)):
        paren.replace(paren.this)
    return repr(tree)


def test_dataset_text_reads_the_parts_asked_for():
    assert query.sql(dataset_text.text_of()) == (
        "(COALESCE(d.name, '') || ' ' || COALESCE(d.description_text, '') || ' ' || COALESCE(d.readme_text, ''))")
    assert query.sql(dataset_text.text_of((Part.README,), alias="x")) == "(COALESCE(x.readme_text, ''))"


def test_has_words_asks_the_index_first_then_the_text():
    sql = query.sql(dataset_text.has_words("infant | toddler", (Part.TITLE,)))
    assert sql.startswith("(d.search_tsv @@ to_tsquery('bidseye_english', 'infant | toddler') AND ")
    assert "TRANSLATE((COALESCE(d.name, '')), '/', ' ')" in sql
    assert "readme_text" not in sql


def test_a_pattern_of_whole_words():
    sql = query.sql(dataset_text.matches_pattern("women", "women", ignore_case=True, whole_words=True,
                                                 not_before="'"))
    assert sql.endswith(r"~* '(^|[^[:alnum:]_])women($|[^[:alnum:]_''])')")
    assert query.sql(dataset_text.matches_pattern("7T", "7t")).endswith(" ~ '7T')")


def test_mentions_words_stemmed_or_as_written():
    stemmed = query.sql(dataset_text.mentions(["infant", "older-adults"]))
    assert "to_tsquery('bidseye_english', 'infant | (older <-> adults)')" in stemmed
    written = query.sql(dataset_text.mentions(["older adults"], how=Match.WHOLE_WORDS))
    assert r"~* '(^|[^[:alnum:]_])(older[ -]adults)($|[^[:alnum:]_])'" in written


def test_conditions_combine_before_they_are_rendered():
    women = participants.has_row(compare_columns(participants.ROW, sex="female"))
    said = dataset_text.mentions(["women"], how=Match.WHOLE_WORDS)
    either = query.sql(women | said)
    assert either.startswith("EXISTS(SELECT 1 FROM bids_participants AS uk WHERE uk.dataset_id = d.id "
                             "AND uk.sex = 'female') OR (d.search_tsv @@")
    assert query.sql(~women).startswith("NOT EXISTS(")


def test_where_says_values_without_sql():
    row = compare_columns("p", sex="female", age=AtLeast(18), diagnosis=OneOf(("adhd", "asd")))
    assert query.sql(row) == "p.sex = 'female' AND p.age >= 18 AND p.diagnosis IN ('adhd', 'asd')"
    assert query.sql(compare_columns(participants.ROW, age=Below(2.5))) == "uk.age < 2.5"
    assert query.sql(compare_columns(participants.ROW, sex=RECORDED)) == "NOT uk.sex IS NULL"
    escape = participants.has_row(participants.where_sql("p.age > 0 AND p.age < p.age_onset"), row="p")
    assert "p.age < p.age_onset" in query.sql(escape)


def test_the_tier_conditions_are_the_ones_written_as_text_before():
    # Written by hand until the conditions became expressions (same tree, other spelling).
    assert _tree(query.sql(participants.has_row(compare_columns(participants.ROW, sex=RECORDED)))) == _tree(
        "EXISTS (SELECT 1 FROM bids_participants uk WHERE uk.dataset_id = d.id AND uk.sex IS NOT NULL)")
    assert _tree(query.sql(dataset_text.has_words("infant"))) == _tree(
        "(d.search_tsv @@ to_tsquery('bidseye_english', 'infant') AND TO_TSVECTOR('bidseye_english_all', TRANSLATE("
        "(COALESCE(d.name, '') || ' ' || COALESCE(d.description_text, '') || ' ' || COALESCE(d.readme_text, '')), "
        "'/', ' ')) @@ to_tsquery('bidseye_english', 'infant'))")


def test_quotes_in_a_search_are_escaped():
    assert search_index.matches("d", "alzheimer's") == "d.search_tsv @@ to_tsquery('bidseye_english', 'alzheimer''s')"


def test_word_forms_are_checked_on_the_exact_vector():
    assert search_index.matches_in_forms("d", "age", forms="ageing") == (
        "(d.search_tsv @@ to_tsquery('bidseye_english', 'age') "
        "AND d.search_tsv_exact @@ to_tsquery('bidseye_simple', 'ageing'))")


def test_only_in_papers_excludes_the_datasets_own_text():
    assert query.sql(papers.only_in_papers("sleep")) == (
        "(d.search_tsv_papers @@ to_tsquery('bidseye_english', 'sleep') "
        "AND NOT d.search_tsv @@ to_tsquery('bidseye_english', 'sleep'))")


def test_recorded_in_rows_and_columns():
    assert query.sql(participants.has_row(compare_columns(participants.ROW, sex=RECORDED))) == (
        "EXISTS(SELECT 1 FROM bids_participants AS uk WHERE uk.dataset_id = d.id AND NOT uk.sex IS NULL)")
    assert query.sql(dataset_columns.recorded("age_min", "age_max")) == (
        "NOT d.age_min IS NULL OR NOT d.age_max IS NULL")
    assert query.sql(file_metadata.key_recorded("Manufacturer")).endswith(
        "AND NOT NULLIF(TRIM(uk.other_entities ->> 'Manufacturer'), '') IS NULL)")


def test_datasets_with_files_is_one_with_query_per_lookup():
    func = compare_columns("o", datatype="func")
    first = file_metadata.datasets_with_files("o", [func])
    again = file_metadata.datasets_with_files("o", [compare_columns("o", datatype="func")])
    assert first.cte is not None and again.cte is not None and first.cte[0] == again.cte[0]
    assert query.sql(first.select) == f"SELECT dataset_id FROM {first.cte[0]}"
    assert query.sql(first.cte[1]) == "SELECT DISTINCT o.dataset_id FROM bids_objects AS o WHERE (o.datatype = 'func')"


def test_rows_of_any_table_of_the_dataset():
    pipeline = exp.column("pipeline", table="dv").eq(exp.Literal.string("fmriprep"))
    assert query.sql(rows.has_row("bids_derivatives", pipeline, row="dv")) == (
        "EXISTS(SELECT 1 FROM bids_derivatives AS dv WHERE dv.dataset_id = d.id AND dv.pipeline = 'fmriprep')")
    assert query.sql(rows.value_of("bids_objects", exp.Count(this=exp.Star()), row="o", alias="base")) == (
        "(SELECT COUNT(*) FROM bids_objects AS o WHERE o.dataset_id = base.id)")
    assert query.sql(derivatives.any_derivative(pipeline=OneOf(("fmriprep",)))).endswith(
        "AND dv.pipeline IN ('fmriprep'))")
    # The text form the model reads keeps the prompt's spelling.
    assert query.written(rows.has_row("bids_derivatives", pipeline, row="dv")) == (
        "EXISTS (SELECT 1 FROM bids_derivatives dv WHERE dv.dataset_id = d.id AND dv.pipeline = 'fmriprep')")


def test_counts_over_participants_and_files():
    assert query.sql(participants.participant_count(compare_columns("p", sex="female"), row="p")) == (
        "(SELECT COUNT(DISTINCT p.participant_id) FROM bids_participants AS p "
        "WHERE p.dataset_id = d.id AND p.sex = 'female')")
    assert query.sql(file_metadata.subject_count(row="o")) == (
        "(SELECT COUNT(DISTINCT o.subject) FROM bids_objects AS o WHERE o.dataset_id = d.id AND NOT o.subject IS NULL)")
    assert query.sql(file_metadata.sidecar_value(exp.column("other_entities", table="o"), ["A", "B"])) == (
        "COALESCE(o.other_entities ->> 'A', o.other_entities ->> 'B')")


def test_sites_and_papers():
    bonn = exp.column("city", table="sp").eq(exp.Literal.string("Bonn"))
    assert query.written(sites.at_place(bonn)) == (
        "EXISTS (SELECT 1 FROM bids_dataset_sites s JOIN bids_site_places sp ON sp.name_raw = s.name_raw "
        "WHERE s.dataset_id = d.id AND sp.city = 'Bonn')")
    assert query.sql(papers.has_primary_paper()) == (
        "EXISTS(SELECT 1 FROM bids_dataset_papers AS dp WHERE dp.dataset_id = d.id AND dp.role = 'primary')")
    assert query.sql(papers.relation("shown")) == "d.paper_relation ->> 'shown'"
