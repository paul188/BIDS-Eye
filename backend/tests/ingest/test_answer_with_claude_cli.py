"""The answer script keeps the model's JSON and nothing around it, and puts
the schema into the message instead of --json-schema."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_BACKFILL = Path(__file__).resolve().parents[3] / "ingest" / "backfill"
if str(_BACKFILL) not in sys.path:
    sys.path.insert(0, str(_BACKFILL))

import answer_with_claude_cli as cli  # noqa: E402


def test_the_json_object_is_taken_out_of_a_fenced_answer() -> None:
    assert json.loads(cli.json_object_text('Here it is:\n```json\n{"summary": "x"}\n```')) == {"summary": "x"}


@pytest.mark.parametrize("text", ["no json here", '{"summary": ', "[1, 2]"])
def test_an_answer_without_a_json_object_is_refused(text: str) -> None:
    with pytest.raises(cli.ClaudeCallError):
        cli.json_object_text(text)


def test_the_message_carries_schema_and_prompt() -> None:
    message = cli.message_for({"prompt": "Read the dataset below", "schema": {"type": "object"}})
    assert message.startswith('JSON schema of the answer:\n{"type":"object"}')
    assert "Read the dataset below" in message


def test_the_model_that_wrote_most_of_the_answer_is_recorded() -> None:
    answer = {"modelUsage": {"claude-haiku-x": {"outputTokens": 10}, "claude-sonnet-y": {"outputTokens": 900}}}
    assert cli.model_of(answer, "sonnet") == "claude-sonnet-y"
    assert cli.model_of({}, "sonnet") == "sonnet"


def test_answered_prompts_are_not_asked_again(tmp_path: Path) -> None:
    answers = tmp_path / "answers.jsonl"
    answers.write_text(json.dumps({"accession_id": "ds1", "source_hash": "h1", "answer": "{}"}) + "\n")
    assert cli.answered(answers) == {("ds1", "h1")}
    assert cli.answered(tmp_path / "missing.jsonl") == set()
