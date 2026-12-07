"""A group's not_covered list leaves descendants out of what its name means."""
from __future__ import annotations

from vocabulary.concepts import yaml_to_llamaindex as y


def _groups(concepts: dict) -> dict:
    dbs = [{"c": {}} for _ in range(4)]
    y._parse_flat("c", concepts, *dbs, {}, {"c": {}}, None)
    return dbs[2]["c"]


def test_not_covered_codes_leave_the_group_only():
    concepts = {
        "patient": {"label": "patient", "is_group": True, "not_covered": ["asd_sibling_cohort"]},
        "neurodevelopmental": {"label": "neurodevelopmental", "is_group": True, "broader": ["patient"]},
        "adhd": {"label": "ADHD", "standard_code": "adhd", "broader": ["neurodevelopmental"]},
        "asd_sibling_cohort": {"label": "ASD sibling cohort", "standard_code": "asd_sibling_cohort",
                               "broader": ["neurodevelopmental"]},
    }
    groups = _groups(concepts)
    assert groups["patient"] == ["adhd"]
    assert sorted(groups["neurodevelopmental"]) == ["adhd", "asd_sibling_cohort"]


def test_patients_are_not_asd_siblings_or_overweight():
    codes = set(y.group_db["diagnosis"]["patients"])
    assert "parkinsons_disease" in codes and "obesity" in codes
    assert not codes & {"asd_sibling_cohort", "overweight"}
