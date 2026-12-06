"""The answer schema the planning model is sent: field descriptions, no
titles and no class docstrings (those repeat the system prompt or are notes
for developers)."""

from __future__ import annotations

import json

from preprocess.understand import initial_plan


def test_the_schema_has_no_titles_or_class_docstrings() -> None:
    for with_kept_forms in (False, True):
        schema = initial_plan._plan_output_schema(with_kept_forms)
        text = json.dumps(schema)
        assert '"title"' not in text
        assert "description" not in schema
        assert all("description" not in definition for definition in schema["$defs"].values())
        # Field descriptions stay.
        assert "One sentence restating" in schema["properties"]["natural_language_summary"]["description"]


def test_a_property_named_title_would_stay() -> None:
    node = {"title": "Plan", "properties": {"title": {"title": "Title", "type": "string"}}}
    assert initial_plan._without_titles(node) == {"properties": {"title": {"type": "string"}}}


def test_the_ordering_examples_reach_the_model() -> None:
    # They were in the Ordering docstring, which is no longer sent.
    description = initial_plan._plan_output_schema()["properties"]["ordering"]["description"]
    assert "{sort_key: subjects, direction: DESC, limit: 10}" in description
    assert "{limit: 5}" in description
