"""export() and import_answers() against the real tables: the prompts export
writes are the ones run() would send, and an answer goes through the same
parsing, quote check and write; an answer to an older README is skipped."""

from __future__ import annotations

import io
import json

from sqlalchemy import text

from services.indexing import readme_profile as rp
from services.indexing import readme_profile_runner as runner
from tests.postgres import needs_postgres, run_on
from tests.services.indexing.test_readme_profile import README, _answer

_INSERT = text(
    "INSERT INTO bids_datasets (id, root_path, description, name, bids_version, dataset_type, "
    "source_type, accession_id, readme_text, study_domain) VALUES (gen_random_uuid(), :root, "
    "'{}', :name, 'unknown', 'raw', 'openneuro', :acc, :readme, :domain)")


def _migrated(url: str) -> None:
    from alembic import command

    from services.schema.revision import alembic_config

    command.upgrade(alembic_config(url), "head")


@needs_postgres
def test_export_then_import_stores_the_profile_once(empty_database: str) -> None:
    _migrated(empty_database)

    async def work(engine):
        async with engine.begin() as conn:
            for acc, readme in (("ds999999", README), ("ds999998", "Short README about faces.")):
                await conn.execute(_INSERT, {"root": f"/test/{acc}", "name": "Reward in BD", "acc": acc,
                                             "readme": readme, "domain": "Reward processing"})
        out = io.StringIO()
        exported = await runner.export(engine, out)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        first = next(line for line in lines if line["accession_id"] == "ds999999")
        source = rp.ProfileSource(accession_id="ds999999", name="Reward in BD", readme=README,
                                  study_domain="Reward processing")
        assert first["prompt"] == rp.build_prompt(source)
        assert first["source_hash"] == source.source_hash()
        assert first["system"] == rp.SYSTEM_PROMPT and first["schema"] == rp.response_schema()

        other = next(line for line in lines if line["accession_id"] == "ds999998")
        answers = [
            json.dumps({"accession_id": "ds999999", "source_hash": first["source_hash"],
                        "answer": _answer(), "model": "claude-test"}),
            json.dumps({"accession_id": "ds999998", "source_hash": "older README",
                        "answer": _answer(), "model": "claude-test"}),
            json.dumps({"accession_id": "ds999997", "source_hash": other["source_hash"],
                        "answer": _answer()}),
        ]
        dry = await runner.import_answers(engine, answers, dry_run=True, codes=False)
        stats = await runner.import_answers(engine, answers, codes=False)
        again = await runner.export(engine, None)
        async with engine.connect() as conn:
            row = (await conn.execute(text(
                "SELECT llm_conditions, llm_profile_meta FROM bids_datasets "
                "WHERE accession_id = 'ds999999'"))).one()
            facts = (await conn.execute(text(
                "SELECT kind, term, role, verified FROM bids_dataset_facts ORDER BY kind, term"))).all()
        return exported, dry, stats, again, row, facts

    exported, dry, stats, again, row, facts = run_on(empty_database, work)
    assert exported["exported"] == 2
    assert dry["done"] == 1 and stats["done"] == 1
    assert stats["stale"] == 1 and stats["gone"] == 1 and stats["unverified"] == 2
    assert again["exported"] == 1 and again["skipped"] == 1
    assert row.llm_conditions == "bipolar disorder"
    assert row.llm_profile_meta["model"] == "claude-test"
    assert ("condition", "bipolar disorder", "patients", True) in facts
    assert ("condition", "schizophrenia", "patients", False) in facts
    # Kinds that 0012 allows.
    assert ("design", "event-related design", None, True) in facts
    assert ("stimulus", "natural photographs", None, True) in facts


@needs_postgres
def test_a_line_that_is_not_an_answer_stops_the_import(empty_database: str) -> None:
    _migrated(empty_database)

    async def work(engine):
        try:
            await runner.import_answers(engine, ['{"accession_id": "ds1"}'], codes=False)
        except runner.AnswerFileError as exc:
            return str(exc)
        return None

    assert "line 1" in (run_on(empty_database, work) or "")
