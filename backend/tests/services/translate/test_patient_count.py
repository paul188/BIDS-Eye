""""At least N patients with X" counts the participants who have the diagnosis.
Datasets that do not record it go to the uncertain tier; datasets whose
participant rows show fewer are left out."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[4]
for _p in ("backend/llm", "backend/vocabulary"):
    if str(_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(_ROOT / _p))

import cohort_count  # noqa: E402
from services.sources.comparisons import Above, AtLeast, AtMost, Below  # noqa: E402
import group_labels  # noqa: E402
import sqlglot  # noqa: E402
from preprocess import (  # noqa: E402
    ParticipantGroup, QueryPlan, RAGField, ResolvedTerms, ScanRequirement,
    _build_augmented_question,
)
from config.settings import settings_obj  # noqa: E402
from services.fulltext.text_search import Clause  # noqa: E402
from services.uncertain import classify as tier_classify, tier as uncertain_tier  # noqa: E402
from services.translate.sql_rewriter import rewrite_generated_sql  # noqa: E402

PD = ResolvedTerms(field=RAGField.DIAGNOSIS, term_to_codes={
    "Parkinson's disease": ["parkinsons_disease", "de_novo_parkinsons"]})
EEG = ResolvedTerms(field=RAGField.DATATYPE, term_to_codes={"EEG": ["electroencephalography"]})


def _plan(minimum=40, diagnosis=("Parkinson's disease",), scans=()):
    return QueryPlan(
        natural_language_summary="Summary.",
        groups=[ParticipantGroup(group_name="patients", diagnosis_terms=list(diagnosis),
                                 min_subjects=minimum)],
        scan_requirements=[ScanRequirement(scan_terms=list(scans))] if scans else [],
    )


def _where(condition: str):
    """The WHERE condition of a query on the datasets, as the tier and the chips get it."""
    return sqlglot.parse_one(f"SELECT 1 FROM bids_datasets AS d WHERE {condition}",
                             read="postgres").args["where"].this


# ── the count itself ────────────────────────────────────────────────────────────

PD_COHORT = cohort_count.Cohort(40, ("parkinsons_disease", "de_novo_parkinsons"))
NEW_PLACEHOLDER = "participants_with('diagnosis parkinsons_disease,de_novo_parkinsons') >= 40"


def test_the_placeholder_and_its_expansion():
    text = cohort_count.placeholder(PD_COHORT)
    assert text == NEW_PLACEHOLDER
    sql = cohort_count.expand(f"SELECT 1 FROM bids_datasets d WHERE {text}")
    assert "participants_with" not in sql
    assert "cohort_n.diagnosis IN ('parkinsons_disease', 'de_novo_parkinsons')" in sql
    assert sql.rstrip().endswith(">= 40")
    assert cohort_count.find(_where(sql.split("WHERE ", 1)[1])) == PD_COHORT


def test_the_older_placeholder_of_stored_translations_is_still_read():
    sql = cohort_count.expand("SELECT 1 FROM bids_datasets d WHERE "
                              "patients_with('parkinsons_disease, de_novo_parkinsons') >= 40")
    assert cohort_count.find(_where(sql.split("WHERE ", 1)[1])) == PD_COHORT


def test_the_count_is_found_after_the_sql_was_printed_again():
    printed = _where(cohort_count.confirmed_sql(cohort_count.Cohort(12, ("adhd",)))).sql(dialect="postgres")
    assert cohort_count.find(_where(f"({printed})")) == cohort_count.Cohort(12, ("adhd",))


def test_the_models_own_count_is_not_taken_for_the_expanded_one():
    # Same shape, but it counts coded rows only: under its own alias it stays
    # an ordinary condition, as before.
    own = cohort_count.confirmed_sql(cohort_count.Cohort(12, ("adhd",))).replace(cohort_count.ALIAS, "p")
    assert cohort_count.find(_where(own)) is None
    assert cohort_count.find(_where("d.n_subjects >= 12")) is None


def test_more_than_is_one_more():
    sql = cohort_count.expand("WHERE patients_with('adhd') > 39")
    assert sql.rstrip().endswith(">= 40")


def test_group_columns_count_under_the_names_of_the_vocabulary():
    labels = group_labels.labels_for(["parkinsons_disease"])
    assert {"pd", "parkinson", "parkinson's disease"} <= set(labels)
    sql = cohort_count.confirmed_sql(cohort_count.Cohort(40, ("parkinsons_disease",)))
    assert "LOWER(cohort_g.key) IN ('group'" in sql and "'pd'" in sql
    # Rows without extra columns hold JSON null, which has no keys to read.
    assert "JSON_TYPEOF(cohort_n.extra) = 'object'" in sql


def test_a_stored_subject_count_replaces_the_file_table():
    from sqlglot import exp
    from services.sources import dataset_columns
    stored = dataset_columns.value("n_subjects", exp.Literal.number(0))
    sql = cohort_count.possible_sql(cohort_count.Cohort(40, ("parkinsons_disease",)), subject_count=stored)
    assert "bids_objects" not in sql and "COALESCE(d.n_subjects, 0)" in sql


def test_possible_counts_rows_that_say_nothing_and_subjects_without_a_row():
    sql = cohort_count.possible_sql(cohort_count.Cohort(40, ("parkinsons_disease",)))
    assert sql.rstrip().endswith(">= 40)")
    # A control label is recognised, so a control is no open row.
    assert "'control'" in sql and "'ctl'" in sql and "'pd'" in sql
    assert "cohort_k.diagnosis IS NULL" in sql
    assert "COUNT(DISTINCT cohort_s.subject)" in sql


@pytest.mark.parametrize("cohort", [
    cohort_count.Cohort(40), cohort_count.Cohort(40, ("bad code!",)), cohort_count.Cohort(0, ("adhd",)),
    cohort_count.Cohort(40, sex="not a code!")])
def test_no_placeholder_without_a_usable_criterion_or_number(cohort):
    assert cohort_count.placeholder(cohort) is None


# ── age and sex in the count ────────────────────────────────────────────────────

OVER_50 = cohort_count.Cohort(40, low=Above(50))


def test_an_age_is_counted_on_the_same_participants():
    text = cohort_count.placeholder(OVER_50)
    assert text == "participants_with('age above 50') >= 40"
    sql = cohort_count.expand(text)
    assert "cohort_n.age > 50" in sql and "cohort_n.diagnosis" not in sql
    assert cohort_count.find(_where(sql)) == OVER_50


@pytest.mark.parametrize("cohort", [
    cohort_count.Cohort(40, ("parkinsons_disease",), Above(50), None, "female"),
    cohort_count.Cohort(5, (), AtLeast(18), Below(30)),
    cohort_count.Cohort(20, (), None, AtMost(12.5), "male"),
])
def test_placeholder_expansion_and_find_agree(cohort):
    text = cohort_count.placeholder(cohort)
    assert cohort_count.parse(re.search(r"'(.*)'", text).group(1), cohort.minimum) == cohort
    assert cohort_count.find(_where(cohort_count.expand(text))) == cohort


@pytest.mark.parametrize("spec", ["age over 50", "age above", "sex", "diagnosis", "colour red", ""])
def test_a_placeholder_the_model_garbled_is_left_alone(spec):
    assert cohort_count.parse(spec, 40) is None
    assert cohort_count.expand(f"participants_with('{spec}') >= 40") == f"participants_with('{spec}') >= 40"


def test_possible_needs_ages_unrecorded_or_in_range():
    sql = cohort_count.possible_sql(OVER_50)
    assert "cohort_k.age IS NULL OR cohort_k.age > 50" in sql
    # Without any age per participant, the dataset's own range may still rule it out.
    assert "d.age_max > 50" in sql


# ── the filter line ─────────────────────────────────────────────────────────────

def test_the_filter_line_counts_patients_and_not_all_subjects():
    augmented = _build_augmented_question(_plan(), [PD])
    line = next(ln for ln in augmented.splitlines() if ln.startswith("  participants ("))
    assert line.endswith(NEW_PLACEHOLDER)
    assert "add no other count" in line
    assert "COUNT(DISTINCT o.subject)" not in augmented


def test_a_minimum_without_a_diagnosis_is_still_the_size_of_the_dataset():
    plan = QueryPlan(natural_language_summary="Summary.",
                     groups=[ParticipantGroup(group_name="all", min_subjects=50)],
                     description_search="memory")
    augmented = _build_augmented_question(plan, [])
    assert "HAVING COUNT(DISTINCT o.subject) >= 50" in augmented
    assert "participants_with" not in augmented


def test_healthy_controls_are_not_counted_as_a_diagnosis():
    plan = QueryPlan(
        natural_language_summary="Summary.",
        groups=[ParticipantGroup(group_name="hc", diagnosis_terms=["healthy controls"], min_subjects=20)])
    resolved = [ResolvedTerms(field=RAGField.DIAGNOSIS, term_to_codes={"healthy controls": ["healthy_control"]})]
    augmented = _build_augmented_question(plan, resolved)
    assert "participants_with" not in augmented
    assert "HAVING COUNT(DISTINCT o.subject) >= 20" in augmented


# ── the rewriter and the tier ───────────────────────────────────────────────────

# What the SQL model writes from the filter lines: the diagnosis condition and
# the copied placeholder.
MODEL_SQL = (
    "SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id "
    "WHERE (EXISTS (SELECT 1 FROM bids_participants p WHERE p.dataset_id = d.id "
    "AND p.diagnosis IN ('parkinsons_disease', 'de_novo_parkinsons')) OR text_match('parkinson', 'short')) "
    f"AND {NEW_PLACEHOLDER} "
    "GROUP BY d.id"
)


def _final_sql(monkeypatch, tier: bool) -> str:
    monkeypatch.setattr(settings_obj, "UNCERTAIN_TIER", tier)
    augmented = _build_augmented_question(_plan(), [PD])
    return " ".join(rewrite_generated_sql(MODEL_SQL, augmented).sql.split())


def test_without_the_tier_only_counted_patients_pass(monkeypatch):
    sql = _final_sql(monkeypatch, tier=False)
    assert "participants_with" not in sql
    assert re.search(r"cohort_n\.diagnosis IN \('parkinsons_disease', 'de_novo_parkinsons'\).*>= 40", sql)
    assert "HAVING" not in sql.upper()
    assert uncertain_tier.LEVEL_COLUMN not in sql


def test_with_the_tier_an_unrecorded_count_is_uncertain_and_a_smaller_one_is_out(monkeypatch):
    sql = _final_sql(monkeypatch, tier=True)
    assert uncertain_tier.LEVEL_COLUMN in sql
    assert "cohort_k.diagnosis IS NULL" in sql
    assert "how many participants have the diagnosis is not recorded" in sql
    # Not confirmed and not unknown is excluded: the count has no "possible" branch.
    state = re.search(r"CASE WHEN ev\.confirmed_(\d) THEN 0 WHEN ev\.probable_\1 THEN 1 ELSE 3 END", sql)
    assert state, "no confirmed / uncertain / excluded state for the count"


def test_an_unsure_count_and_an_unsure_diagnosis_count_once(monkeypatch):
    # Both are unsure because no participant row records the diagnosis: a
    # stroke dataset with ages but no diagnosis column stays (site gold, 2026-12-05).
    sql = _final_sql(monkeypatch, tier=True)
    kept = sql[sql.rindex("WHERE GREATEST"):]
    diagnosis, count = re.findall(r"(evidence\.u\d) > 0 THEN 1 ELSE 0 END\)", kept)[:2]
    assert re.search(rf"- \(CASE WHEN {count} > 0 AND \({diagnosis} > 0\) AND evidence\.diagnosis_alone_\d THEN 1", kept)
    # Only rows that record no diagnosis and fit the rest make the count open.
    assert "cohort_o.diagnosis IS NULL" in sql


def test_the_tier_recognises_the_count_after_the_sql_was_printed_again():
    soft = tier_classify.classify(Clause.read(_where(cohort_count.confirmed_sql(cohort_count.Cohort(40, ("parkinsons_disease",))))), "d")
    assert soft is not None and soft.kind == "patient_count"
    assert soft.known is None and "cohort_k" in soft.probable


def test_the_count_has_one_weaker_piece_so_its_score_needs_no_source_group():
    soft = tier_classify._patient_count(_where(cohort_count.confirmed_sql(cohort_count.Cohort(40, ("parkinsons_disease",)))), "d")
    (piece,) = soft.weaker
    assert soft.score_sql("u0", []) == (
        f"CASE WHEN u0 = 0 THEN 1 WHEN u0 = 1 THEN {piece.score():g} ELSE 0 END")


def test_the_tier_reads_the_stored_subject_count():
    soft = tier_classify._patient_count(_where(cohort_count.confirmed_sql(cohort_count.Cohort(40, ("parkinsons_disease",)))), "d")
    assert "d.n_subjects" in soft.probable and "bids_objects" not in soft.probable


def test_the_filter_chips_can_read_the_query(monkeypatch):
    from services.results.display.chips import describe
    monkeypatch.setattr(settings_obj, "UNCERTAIN_TIER", False)
    augmented = _build_augmented_question(_plan(), [PD])
    rewritten = rewrite_generated_sql(MODEL_SQL, augmented)
    chips = describe(rewritten.filter_sql or rewritten.sql)
    assert chips, "no chips for a diagnosis with a patient count"


# ── "at least N participants" without a diagnosis ───────────────────────────────

_JOINED = ("SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id "
           "%s JOIN bids_participants p ON p.dataset_id = d.id %s GROUP BY d.id "
           "HAVING COUNT(DISTINCT p.participant_id) >= 100")


@pytest.mark.parametrize("side", ["LEFT", ""])
def test_a_join_on_participants_only_to_count_them_becomes_the_subject_count(monkeypatch, side):
    monkeypatch.setattr(settings_obj, "UNCERTAIN_TIER", False)
    sql = rewrite_generated_sql(_JOINED % (side, ""), "datasets with at least 100 participants").sql
    assert "bids_participants" not in sql
    assert re.search(r"HAVING COUNT\(DISTINCT o\.subject\) >= 100", sql)


def test_a_count_of_filtered_participants_is_left_alone(monkeypatch):
    monkeypatch.setattr(settings_obj, "UNCERTAIN_TIER", False)
    sql = rewrite_generated_sql(_JOINED % ("", "WHERE p.sex = 'female'"), "at least 100 women").sql
    assert "bids_participants" in sql and "p.participant_id" in sql


# ── the count is put in by the rewriter, not left to the model ──────────────────

OWN_COUNT_SQL = (
    "SELECT {{COLS}} FROM bids_datasets d LEFT JOIN bids_objects o ON o.dataset_id = d.id "
    "WHERE (EXISTS (SELECT 1 FROM bids_participants p WHERE p.dataset_id = d.id "
    "AND p.diagnosis IN ('parkinsons_disease', 'de_novo_parkinsons')) OR text_match('parkinson', 'short')) "
    "AND (SELECT COUNT(DISTINCT p.participant_id) FROM bids_participants p WHERE p.dataset_id = d.id "
    "AND p.diagnosis IN ('parkinsons_disease', 'de_novo_parkinsons')) >= 40 "
    "GROUP BY d.id%s"
)
_OWN_HAVING = (" HAVING (SELECT COUNT(*) FROM bids_participants p WHERE p.dataset_id = d.id "
               "AND p.diagnosis = 'parkinsons_disease') >= 40")


@pytest.mark.parametrize("having", ["", _OWN_HAVING])
def test_the_models_own_count_is_replaced(monkeypatch, having):
    monkeypatch.setattr(settings_obj, "UNCERTAIN_TIER", False)
    augmented = _build_augmented_question(_plan(), [PD])
    sql = " ".join(rewrite_generated_sql(OWN_COUNT_SQL % having, augmented).sql.split())
    assert sql.count("cohort_n.diagnosis IN") == 1
    assert "COUNT(DISTINCT p.participant_id)" not in sql and "HAVING" not in sql.upper()
    # The diagnosis condition itself stays.
    assert "p.diagnosis IN ('parkinsons_disease', 'de_novo_parkinsons')" in sql


def test_the_count_is_added_when_the_model_wrote_none(monkeypatch):
    monkeypatch.setattr(settings_obj, "UNCERTAIN_TIER", False)
    augmented = _build_augmented_question(_plan(), [PD])
    plain = MODEL_SQL.replace(f" AND {NEW_PLACEHOLDER}", "")
    assert "participants_with" not in plain
    sql = rewrite_generated_sql(plain, augmented).sql
    assert sql.count("cohort_n.diagnosis IN") == 1


def test_a_copied_count_is_not_added_twice(monkeypatch):
    monkeypatch.setattr(settings_obj, "UNCERTAIN_TIER", False)
    augmented = _build_augmented_question(_plan(), [PD])
    assert rewrite_generated_sql(MODEL_SQL, augmented).sql.count("cohort_n.diagnosis IN") == 1


def test_no_filter_line_no_count(monkeypatch):
    monkeypatch.setattr(settings_obj, "UNCERTAIN_TIER", False)
    sql = rewrite_generated_sql(OWN_COUNT_SQL % "", "datasets with Parkinson's patients").sql
    assert "cohort_n" not in sql and "COUNT(DISTINCT p.participant_id)" in sql


def test_an_unsure_count_of_an_age_is_ordered_by_what_the_text_says():
    # "At least 5 children aged 2 to 12" with no ages recorded: a README that
    # names children first, one silent about ages next, one naming only other
    # age groups last; all three stay (gold qp03, 2026-12-06).
    cohort = cohort_count.Cohort(5, low=AtLeast(2), high=AtMost(12))
    soft = tier_classify.classify(Clause.read(_where(cohort_count.confirmed_sql(cohort))), "d")
    assert soft is not None and soft.kind == "patient_count"
    said = {piece.said: piece for piece in soft.evidence}
    assert list(said) == list(tier_classify.AgeText)
    named, silent, other = (said[s] for s in tier_classify.AgeText)
    assert named.score() > silent.score() > other.score() > 0
    assert "children" in named.asked_words and "adults" in named.other_words
    # The three split the datasets the count kept, and nothing else.
    kept = tier_classify.ProbableParticipantsNotCountedEvidence(cohort, alias="d").sql()
    for piece in (named, silent, other):
        assert piece.sql().startswith(f"({kept}) AND ")
    assert "THEN 1" in soft.score_sql("s", ["TRUE"] * 3)
