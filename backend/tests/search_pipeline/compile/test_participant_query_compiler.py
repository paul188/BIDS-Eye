"""The deterministic compiler for cohort plans (search_pipeline/compile/participant_query_compiler.py)."""
from __future__ import annotations

import pytest

import preprocess
from preprocess.resolve.fields.diagnoses import line_groups
from preprocess import Ordering, ParticipantCriterion, ParticipantGroup, CheckedPlan, ScanRequirement
from preprocess import FilterKind as K
from search_pipeline.compile import participant_query_compiler as pqc
from services.schema.fields import CatalogueField
from tests.filter_helpers import db_miss, line, lines, missed
from tests.helpers import participant_group

SCZ = ["schizophrenia", "schizophrenia_with_avh"]
HC = ["healthy_control", "healthy_volunteer"]
FMRI_LINE = ("EXISTS (SELECT 1 FROM bids_objects o2 WHERE o2.dataset_id = d.id "
             "AND (o2.datatype = 'functional_mri' OR o2.suffix = 'fmri_bold'))")


def _plan(*groups, operator="AND", **fields) -> CheckedPlan:
    return CheckedPlan(
        natural_language_summary="demo",
        groups=[participant_group(name=f"g{i}", diagnosis=list(terms))
                for i, terms in enumerate(groups)],
        group_operator=operator,
        **fields,
    )


def _resolved(**term_to_codes) -> dict:
    return {CatalogueField.DIAGNOSIS: {k.replace("_", " "): v for k, v in term_to_codes.items()}}



RESOLVED = _resolved(schizophrenia=SCZ, healthy_controls=HC, adhd=["adhd"])


def test_two_groups_are_two_requirements() -> None:
    result = pqc.compile_plan(_plan(["schizophrenia"], ["ADHD"]), RESOLVED)
    assert result.sql is not None and result.reason == ""
    sql = result.sql
    assert sql.startswith("SELECT {{COLS}}\nFROM bids_datasets d\n")
    assert sql.endswith("GROUP BY d.id")
    assert sql.count("EXISTS (SELECT 1 FROM bids_participants p_cohort") == 2
    assert "p_cohort.diagnosis IN ('schizophrenia', 'schizophrenia_with_avh')" in sql
    assert "p_cohort.diagnosis IN ('adhd')" in sql
    assert ") AND (" in sql
    # Each cohort keeps its own short-field text fallback.
    assert sql.count("text_match(") == 2


def test_the_group_operator_is_kept() -> None:
    sql = pqc.compile_plan(_plan(["schizophrenia"], ["ADHD"], operator="OR"), RESOLVED).sql
    assert sql is not None and ") OR (" in sql and ") AND (" not in sql


def test_diagnoses_within_one_group_are_alternatives() -> None:
    sql = pqc.compile_plan(_plan(["schizophrenia", "ADHD"]), RESOLVED).sql
    assert sql is not None
    assert sql.count("bids_participants p_cohort") == 1
    assert "IN ('schizophrenia', 'schizophrenia_with_avh', 'adhd')" in sql


def test_a_single_diagnosis_compiles() -> None:
    sql = pqc.compile_plan(_plan(["schizophrenia"]), RESOLVED).sql
    assert sql is not None and sql.count("bids_participants p_cohort") == 1


def test_terms_match_whatever_their_case() -> None:
    assert pqc.compile_plan(_plan(["Schizophrenia "]), RESOLVED).sql is not None


def test_scan_conditions_come_from_the_filter_lines() -> None:
    plan = _plan(["schizophrenia"], ["ADHD"],
                 scan_requirements=[ScanRequirement(scan_terms=["fMRI"])])
    augmented = lines(line(K.DIAGNOSIS, "(EXISTS (SELECT 1) OR text_match('x', 'short'))"),
                      line(K.SCAN, FMRI_LINE, "fMRI"))
    sql = pqc.compile_plan(plan, RESOLVED, augmented).sql
    assert sql is not None
    assert f"WHERE {FMRI_LINE} AND ((EXISTS" in sql
    # The cohorts stay two requirements next to the scan: no flattened IN list.
    assert sql.count("bids_participants p_cohort") == 2


@pytest.mark.parametrize("plan, augmented, reason", [
    (_plan(), None, "nothing to filter"),
    (_plan([]), None, "nothing to filter"),
    (_plan(ordering=Ordering(limit=10)), None, "nothing to filter"),
    (_plan(["schizophrenia"], license_search="cc0"), None, "plan field license_search"),
    (_plan(["schizophrenia"], scan_requirements=[ScanRequirement(scan_terms=["EEG"], required=False)]),
     lines(line(K.SCAN, "EXISTS (SELECT 1 FROM bids_objects o2)", "EEG")), "negated scan without a filter line"),
    (_plan(["schizophrenia"], scan_requirements=[ScanRequirement(scan_terms=["EEG"], same_subject=True)]),
     lines(line(K.SCAN, "EXISTS (SELECT 1 FROM bids_objects o2)", "EEG")), "scan requirement is per subject"),
    (_plan(["schizophrenia"], scan_requirements=[ScanRequirement(scan_terms=["EEG"])]),
     lines(line(K.DIAGNOSIS, "(d.x = 1)")), "scan requirement without a resolved condition"),
    (_plan(["schizophrenia"]), lines(line(K.DIAGNOSIS, "(d.x = 1)"), line(K.INSTITUTION, "d.x = 1", "x")),
     "filter line not supported: institution"),
    (_plan(["schizophrenia"]), lines(line(K.DIAGNOSIS, "(d.x = 1)"), missed(("scan", "x", None))),
     "vocabulary miss without a text search per term"),
    (_plan(["schizophrenia"]), lines(line(K.DIAGNOSIS, "(d.x = 1)"), db_miss(diagnosis=["x"])),
     "augmented question has DB MISS"),
])
def test_what_needs_interpretation_is_declined_with_a_reason(plan, augmented, reason) -> None:
    result = pqc.compile_plan(plan, RESOLVED, augmented)
    assert result.sql is None
    assert result.reason == reason


def _group(quantifier="some", **criteria) -> ParticipantGroup:
    """A group with one criterion per keyword: dx=[...], sex=[...], handedness=[...], age=(lo, hi)."""
    items = []
    for attribute, value in criteria.items():
        attribute = {"dx": "diagnosis"}.get(attribute, attribute)
        if attribute == "age":
            items.append(ParticipantCriterion(attribute="age", min=value[0], max=value[1]))
        else:
            items.append(ParticipantCriterion(attribute=attribute, terms=list(value)))
    return ParticipantGroup(group_name="g", quantifier=quantifier, criteria=items)


@pytest.mark.parametrize("group, reason", [
    (_group(dx=["schizophrenia"], handedness=["left"]), "group criterion handedness"),
    (_group("none", sex=["male"]), "excluded group beyond a diagnosis"),
    (_group("none", dx=["schizophrenia"], age=(60, None)), "excluded group beyond a diagnosis"),
    (_group("all", dx=["schizophrenia"]), "every participant has a diagnosis"),
])
def test_groups_without_a_filter_line_are_declined(group, reason) -> None:
    plan = _plan(["schizophrenia"])
    plan.groups.append(group)
    assert pqc.compile_plan(plan, RESOLVED).reason == reason


def test_an_excluded_diagnosis_is_no_alternative_of_the_cohorts() -> None:
    # "schizophrenia or ADHD, without healthy controls": the none group has
    # its own line and does not count as an alternative without a condition.
    plan = _plan(["schizophrenia"], ["ADHD"], operator="OR")
    plan.groups.append(_group("none", dx=["epilepsy"]))
    assert plan.plain_excluded_diagnoses == ["epilepsy"]
    sql = pqc.compile_plan(plan, RESOLVED).sql
    assert sql is not None and ") OR (" in sql


def test_complete_filter_lines_are_anded_without_a_diagnosis_group() -> None:
    plan = _plan(scan_requirements=[ScanRequirement(scan_terms=["fMRI"])], species=["primate"])
    augmented = lines(
        line(K.SCAN, FMRI_LINE, "fMRI"),
        line(K.SPECIES, "d.species ~* 'macaque'"),
        line(K.PARTICIPANT_SEX, "EXISTS (SELECT 1 FROM bids_participants p2 WHERE p2.dataset_id = d.id "
                                "AND LOWER(p2.sex) IN ('male', 'm'))"),
        line(K.DATASET_TEXT, "text_match('reward')"),
        line(K.DATASET_SIZE, "d.size_bytes <= 10"),
        line(K.NOT_SEARCHABLE, "", "for machine learning"),
        line(K.SUBJECT_COUNT, "COUNT(DISTINCT o.subject) >= 20"),
    )
    sql = pqc.compile_plan(plan, {}, augmented).sql
    assert sql is not None
    assert FMRI_LINE in sql and "d.species ~* 'macaque'" in sql and "LOWER(p2.sex)" in sql
    assert "text_match('reward')" in sql and "d.size_bytes <= 10" in sql
    assert "machine learning" not in sql
    assert sql.endswith("GROUP BY d.id\nHAVING COUNT(DISTINCT o.subject) >= 20")


def test_healthy_groups_add_no_condition() -> None:
    sql = pqc.compile_plan(_plan(["schizophrenia"], ["healthy controls"]), RESOLVED,
                           lines(line(K.DIAGNOSIS, "(d.x = 1)"))).sql
    assert sql.count("p_cohort.diagnosis IN") == 1 and "healthy" not in sql


def test_a_diagnosis_the_vocabulary_does_not_know_is_searched_in_its_group() -> None:
    augmented = lines(line(K.DIAGNOSIS, "(d.x = 1)"),
                      missed(("diagnosis", "bipolar syndrome", "text_match('bipolar syndrome', 'loose')")))
    sql = pqc.compile_plan(_plan(["bipolar syndrome", "schizophrenia"], operator="OR"), RESOLVED, augmented).sql
    assert "OR text_match('bipolar syndrome', 'short'))" in sql
    assert "'loose'" not in sql   # not ANDed as its own condition


def test_an_unknown_term_with_nothing_searchable_is_left_out() -> None:
    # "-" passes the term check but leaves no word to search: it once put
    # None into the OR list and the join raised TypeError.
    sql = pqc.compile_plan(_plan(["-", "schizophrenia"]), RESOLVED).sql
    assert sql is not None and "p_cohort.diagnosis IN ('schizophrenia'" in sql
    # Nothing else in the group: declined, not an empty "()" condition.
    assert pqc.compile_plan(_plan(["-"]), RESOLVED).sql is None


def test_recorded_facts_replace_their_words() -> None:
    plan = _plan(description_search="fMRIPrep", doi_required=True, min_sessions=3)
    sql = pqc.compile_plan(plan, {}, lines(line(K.DATASET_TEXT, "text_match('fmriprep')"))).sql
    assert "dv.pipeline IN ('fmriprep')" in sql and "text_match" not in sql
    assert "dp.role = 'primary'" in sql
    assert "HAVING COUNT(DISTINCT s.session) < 3" in sql
    vocabulary = lines(missed(("scan", "MRIQC derivatives", "text_match('mriqc derivatives', 'loose')")))
    plan = _plan(scan_requirements=[ScanRequirement(scan_terms=["MRIQC derivatives"])])
    assert "dv.pipeline IN ('mriqc')" in pqc.compile_plan(plan, {}, vocabulary).sql


def test_a_code_that_is_not_a_plain_code_is_never_written_into_sql() -> None:
    resolved = _resolved(schizophrenia=["schizophrenia", "x') OR 1=1 --"])
    result = pqc.compile_plan(_plan(["schizophrenia"]), resolved)
    assert result.sql is None and result.reason == "diagnosis term not resolved"
    result = pqc.compile_plan(_plan(["x') OR 1=1 --"]), RESOLVED)
    assert result.sql is None and result.reason == "diagnosis term not resolved"


def test_every_plan_field_is_known_or_must_be_default() -> None:
    """A field added to CheckedPlan later declines until the compiler learns it."""
    for name, info in CheckedPlan.model_fields.items():
        if name in pqc._KNOWN_PLAN_FIELDS:
            continue
        default = info.get_default(call_default_factory=True)
        annotation = str(info.annotation)
        if "bool" in annotation:
            value = not default
        elif "List" in annotation or "list" in annotation:
            continue   # needs a typed element; covered by the reasons above
        elif "int" in annotation or "float" in annotation:
            value = 3
        elif "Literal" in annotation:
            continue
        else:
            value = "x"
        try:
            plan = _plan(["schizophrenia"], **{name: value})
        except Exception:
            continue   # the field does not accept the probe value
        assert pqc.compile_plan(plan, RESOLVED).reason == f"plan field {name}", name


def test_the_wrapper_returns_only_the_sql() -> None:
    assert pqc.compile_participant_groups(_plan(["schizophrenia"]), RESOLVED).startswith("SELECT {{COLS}}")
    assert pqc.compile_participant_groups(_plan(), RESOLVED) is None


def test_compiled_sql_passes_the_rewriter_and_the_guard() -> None:
    from services import query_guard
    from search_pipeline.compile.sql_rewriter import rewrite_generated_sql
    plan = _plan(["schizophrenia"], ["healthy controls"],
                 scan_requirements=[ScanRequirement(scan_terms=["fMRI"])])
    augmented = lines(line(K.SCAN, FMRI_LINE, "fMRI"))
    rewritten = rewrite_generated_sql(pqc.compile_plan(plan, RESOLVED, augmented).sql, augmented)
    assert "{{COLS}}" not in rewritten.sql and "text_match(" not in rewritten.sql
    assert query_guard.check_static(rewritten.sql) is None


# ── The model path keeps the groups apart too (preprocess.resolve.fields.diagnoses.line_groups)

TERMS = {"schizophrenia": SCZ, "healthy controls": HC}


def test_required_groups_get_one_diagnosis_line_each() -> None:
    found = line_groups(_plan(["Schizophrenia"], ["healthy controls"]), TERMS)
    assert found == [((1, 2), {"schizophrenia": SCZ}), ((2, 2), {"healthy controls": HC})]


def test_one_line_when_the_groups_are_alternatives_or_one_group() -> None:
    for plan in (_plan(["schizophrenia"], ["healthy controls"], operator="OR"),
                 _plan(["schizophrenia", "healthy controls"]),
                 _plan(["schizophrenia"], []),          # a term no group owns
                 _plan()):
        assert line_groups(plan, TERMS) == [(None, TERMS)]


def test_augmented_question_has_a_line_per_required_group() -> None:
    plan = _plan(["schizophrenia"], ["healthy controls"])
    resolved = {CatalogueField.DIAGNOSIS: TERMS}
    text = preprocess.resolve.augment._build_augmented_question(plan, resolved).text
    assert text.count("  diagnosis (participant group") == 2
    assert "IN ('schizophrenia', 'schizophrenia_with_avh'))" in text
    assert "IN ('healthy_control', 'healthy_volunteer'))" in text
    assert "'schizophrenia_with_avh', 'healthy_control'" not in text


def test_an_unknown_scan_term_with_other_words_still_compiles() -> None:
    # "datasets with MRIQC derivatives" with scan_term_alternatives: the hint
    # is "(text_match(...) OR text_match(...))", one search for one term. It
    # was declined as "without a text search per term" and the SQL model
    # wrote it (gold qx06: recall 100% -> 6%, live runs of 2026-12-01).
    plan = _plan(scan_requirements=[ScanRequirement(scan_terms=["MRIQC derivatives"])])
    augmented = lines(missed((
        "scan", "MRIQC derivatives",
        "(text_match('mriqc derivatives', 'loose') OR text_match('mriqc outputs | mriqc reports', 'also'))")))
    sql = pqc.compile_plan(plan, {}, augmented).sql
    assert sql is not None and "bids_derivatives" in sql and "'mriqc'" in sql
    # A plain term with other words keeps both searches together.
    plan = _plan(scan_requirements=[ScanRequirement(scan_terms=["vestibular"])])
    augmented = lines(missed((
        "scan", "vestibular", "(text_match('vestibular', 'loose') OR text_match('caloric', 'also'))")))
    sql = pqc.compile_plan(plan, {}, augmented).sql
    assert "(text_match('vestibular', 'loose') OR text_match('caloric', 'also'))" in sql
