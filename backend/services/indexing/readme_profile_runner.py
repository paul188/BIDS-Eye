"""
services/indexing/readme_profile_runner.py
------------------------------------------
Ask the model for the README profile of each dataset that needs one, and
store it (services/indexing/readme_profile.py builds the prompt and reads
the answer; this module does the model calls and the database).

Writes bids_datasets.llm_profile / llm_conditions / llm_profile_meta and
bids_dataset_facts. A dataset is skipped when its stored profile was made
from the same input with the same prompt version, so a run can be stopped and
repeated at any time, and a changed README redoes only that dataset.

Two callers: the crawler after each cycle, for the datasets it indexed
(ingest/openneuro-crawler/post_crawl.py), and
ingest/backfill/extract_readme_profiles.py, for the whole catalogue or a sample to
review. run() needs a model of LLM profile readme_profile
(backend/llm/llm_config.yaml); the profile has Gemini models only.

export() and import_answers() split run() in two, so the model call can happen
outside the backend: export writes the prompts run() would send, a Claude
session answers them (ingest/backfill/answer_with_claude_cli.py), and import
reads the answers through the same parsing, codes and write as run().
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Dict, Iterable, List, Optional, Sequence

from config.settings import settings_obj
from services.indexing import readme_profile as rp
from services.schema import tables
from services.schema.check import check_schema

log = logging.getLogger(__name__)

DEFAULT_MODEL = settings_obj.README_PROFILE_MODEL
DEFAULT_THINKING = settings_obj.README_PROFILE_THINKING

_SELECT_SQL = """
    SELECT id, accession_id, name, readme_text, dx_status, study_domain,
           study_design, description_text, llm_profile_meta
    FROM bids_datasets
    {where}
    ORDER BY accession_id
"""

_UPDATE_SQL = """
    UPDATE bids_datasets
    SET llm_profile = :profile, llm_conditions = :conditions,
        llm_profile_meta = CAST(:meta AS jsonb)
    WHERE id = :id
"""
_DELETE_FACTS_SQL = "DELETE FROM bids_dataset_facts WHERE dataset_id = :id"
_INSERT_FACT_SQL = """
    INSERT INTO bids_dataset_facts (dataset_id, kind, term, role, code, score, evidence, verified)
    VALUES (:dataset_id, :kind, :term, :role, :code, :score, :evidence, :verified)
"""


class SchemaMissingError(Exception):
    """The database is not at the newest migration, so the columns or fact
    kinds the run writes may be missing."""


class ResolverUnavailableError(Exception):
    """The code resolver could not load, so no codes could be attached."""


class ProfileAnswerError(Exception):
    """The model's answer could not be used, twice."""


class AnswerFileError(Exception):
    """A line of an answers file is not an answer record."""


def code_lookups() -> Dict[str, rp.CodeLookup]:
    """{fact kind: lookup}: diagnosis codes for conditions, task codes for
    paradigms, from the search pipeline's resolver (backend/vocabulary/lookup/retriever.py),
    narrowed to the codes the term itself names (rp.own_codes).

    Raises ResolverUnavailableError when its files or modules are missing:
    importing the retriever reads backend/vocabulary/lists/value_mappings.yaml, and it reads
    name_index.json next to itself.
    """
    import yaml

    try:
        from vocabulary.lookup import retriever as retriever_module
        from vocabulary.concepts.yaml_to_llamaindex import hierarchy_db

        name_index = Path(retriever_module.__file__).resolve().parent / "name_index.json"
        retriever = retriever_module.MetadataRetriever(str(name_index))
    except (ImportError, OSError, ValueError, yaml.YAMLError) as exc:
        raise ResolverUnavailableError(str(exc)) from exc

    def path_of(code: str) -> List[str]:
        return list((hierarchy_db.get(code) or {}).get("path") or [code])

    def lookup_in(field: str) -> rp.CodeLookup:
        def lookup(term: str):
            scored = retriever.retrieve_for_field_multi_scored(field, [term])
            return rp.own_codes([pair for pairs in scored.values() for pair in pairs], path_of)
        return lookup

    return {rp.FactKind.CONDITION: lookup_in("diagnosis"), rp.FactKind.PARADIGM: lookup_in("task")}


def _extract(source: rp.ProfileSource, model: str, thinking: Optional[str]) -> rp.Profile:
    """Ask the model, retrying once when the answer is not usable JSON."""
    from llm_client import llm_generate

    prompt = rp.build_prompt(source)
    last_error: Optional[ValueError] = None
    for _attempt in range(2):
        raw = llm_generate(prompt, profile="readme_profile", system=rp.SYSTEM_PROMPT,
                           models=[model], json_schema=rp.response_schema(),
                           thinking_level=thinking)
        try:
            return rp.parse_response(raw, source)
        except ValueError as exc:
            last_error = exc
    raise ProfileAnswerError(f"unusable answer twice: {last_error}") from last_error


def extract_safe(source: rp.ProfileSource, model: str, thinking: Optional[str]):
    """(source, profile, error) — runs in a worker thread. A failed model call
    or an unusable answer is returned as the error, counted and skipped; a bug
    (in build_prompt, say) is raised and stops the run, instead of reading
    as "model call failed" for every dataset."""
    from llm_client import LLMAllFailedError

    try:
        return source, _extract(source, model, thinking), None
    except (LLMAllFailedError, ProfileAnswerError) as exc:
        return source, None, exc


async def _write(conn: Any, dataset_id: Any, profile: rp.Profile, source: rp.ProfileSource,
                 model: str) -> None:
    from sqlalchemy import text

    meta = rp.meta_record(profile, source, model, datetime.now(timezone.utc).isoformat())
    async with conn.begin():
        await conn.execute(text(_UPDATE_SQL), {
            "id": dataset_id,
            "profile": profile.profile_text(),
            "conditions": rp.studied_conditions_text(profile),
            "meta": json.dumps(meta),
        })
        await conn.execute(text(_DELETE_FACTS_SQL), {"id": dataset_id})
        rows = rp.fact_rows(profile)
        if rows:
            await conn.execute(text(_INSERT_FACT_SQL),
                               [{**row, "dataset_id": dataset_id} for row in rows])


async def _load(engine: Any, accessions: Optional[Sequence[str]]) -> List[Any]:
    """The datasets' rows (all, or those of *accessions*); raises
    SchemaMissingError when the database is behind the newest migration and
    MissingSchemaError (services/schema/check.py) when a table or column is
    missing."""
    from sqlalchemy import text

    accessions = [a for a in (accessions or []) if a]
    where, params = "", {}
    if accessions:
        where, params = "WHERE accession_id = ANY(:acc)", {"acc": list(accessions)}
    await _check_revision(engine)
    async with engine.connect() as conn:
        await check_schema(conn, (tables.datasets, tables.dataset_facts))
        return list((await conn.execute(text(_SELECT_SQL.format(where=where)), params)).mappings().all())


async def _check_revision(engine: Any) -> None:
    """SchemaMissingError when the database is behind the newest migration
    (the new fact kinds are only a CHECK constraint, which check_schema does
    not see). Skipped in the crawler image, which has no Alembic: the backend
    refuses to start on an old database, so the crawler meets a migrated one."""
    try:
        from services.schema.revision import SchemaRevisionError, check_revision
    except ModuleNotFoundError:
        return
    try:
        await check_revision(engine)
    except SchemaRevisionError as exc:
        raise SchemaMissingError(str(exc)) from exc


def _row_key(row: Any) -> str:
    return row["accession_id"] or str(row["id"])


def _count(stats: Counter, profile: rp.Profile) -> None:
    for fact in profile.facts:
        if fact.kind == rp.FactKind.CONDITION:
            stats[f"role:{fact.role}/{'ok' if fact.verified else 'unverified'}"] += 1
    stats["unverified"] += sum(not f.verified for f in profile.facts)


def _review_line(source: rp.ProfileSource, profile: rp.Profile) -> str:
    return json.dumps({
        "accession_id": source.accession_id,
        "profile": profile.profile_text(),
        "conditions_studied": profile.studied_conditions,
        "facts": rp.fact_rows(profile),
    }) + "\n"


async def run(
    engine: Any,
    accessions: Optional[Sequence[str]] = None,
    *,
    model: str = DEFAULT_MODEL,
    thinking: Optional[str] = DEFAULT_THINKING,
    workers: int = 6,
    force: bool = False,
    dry_run: bool = False,
    limit: int = 0,
    codes: bool = True,
    out: Optional[IO[str]] = None,
) -> Counter:
    """Profile the datasets whose profile is missing or stale (default: every
    dataset). Commits after each dataset. Returns counts: done, failed,
    skipped (up to date), unverified (facts whose quote was not found), and
    role:<role>/<ok|unverified> for the conditions.

    Raises MissingSchemaError before any model call when the tables are not
    migrated, and ResolverUnavailableError when codes are wanted but the
    resolver cannot load: facts stored without codes count as done, so a
    broken resolver must stop the run instead of leaving every dataset without
    codes until a forced rerun.
    """
    stats: Counter = Counter()
    rows = await _load(engine, accessions)
    ids = {_row_key(r): r["id"] for r in rows}
    todo = rp.sources_needing_work([dict(r) for r in rows], force=force)
    stats["skipped"] = len(rows) - len(todo)
    if limit:
        todo = todo[:limit]
    log.info("README profiles: %d datasets, %d need a profile (model %s, thinking %s)",
             len(rows), len(todo), model, thinking or "default")
    if not todo:
        return stats

    lookup = code_lookups() if codes else None
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [loop.run_in_executor(pool, extract_safe, source, model, thinking)
                   for source in todo]
        async with engine.connect() as conn:
            for done in asyncio.as_completed(futures):
                source, profile, error = await done
                if error is not None:
                    stats["failed"] += 1
                    log.warning("README profile %s: model call failed: %s",
                                source.accession_id, str(error)[:300])
                    continue
                rp.attach_codes(profile, lookup)
                _count(stats, profile)
                if out is not None:
                    out.write(_review_line(source, profile))
                    out.flush()
                if not dry_run:
                    await _write(conn, ids[source.accession_id], profile, source, model)
                stats["done"] += 1
                if stats["done"] % 50 == 0:
                    log.info("README profiles: %d / %d done", stats["done"], len(todo))
    return stats


async def export(
    engine: Any,
    out: IO[str],
    accessions: Optional[Sequence[str]] = None,
    *,
    force: bool = False,
    limit: int = 0,
) -> Counter:
    """Write one line per dataset whose profile is missing or stale: the
    prompt run() would send, its system prompt and schema, and the input's
    hash, which import_answers() checks. Returns counts: exported, skipped
    (up to date). With out=None it only counts."""
    stats: Counter = Counter()
    rows = await _load(engine, accessions)
    todo = rp.sources_needing_work([dict(r) for r in rows], force=force)
    stats["skipped"] = len(rows) - len(todo)
    if limit:
        todo = todo[:limit]
    for source in todo:
        if out is not None:
            out.write(json.dumps({
                "accession_id": source.accession_id,
                "source_hash": source.source_hash(),
                "system": rp.SYSTEM_PROMPT,
                "prompt": rp.build_prompt(source),
                "schema": rp.response_schema(),
            }, ensure_ascii=False) + "\n")
        stats["exported"] += 1
    return stats


def _answer_record(line: str) -> Dict[str, str]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise AnswerFileError(f"not JSON: {exc}") from exc
    if not isinstance(record, dict) or not all(
            isinstance(record.get(key), str) for key in ("accession_id", "source_hash", "answer")):
        raise AnswerFileError("needs accession_id, source_hash and answer as strings")
    return record


async def import_answers(
    engine: Any,
    answers: Iterable[str],
    *,
    model: str = "",
    dry_run: bool = False,
    codes: bool = True,
    out: Optional[IO[str]] = None,
) -> Counter:
    """Store answers that a model outside the backend gave to export()'s
    prompts, one JSON line each: accession_id, source_hash, answer (the
    model's raw text) and model. The same parsing, quote check, codes and
    write as run().

    A line whose source_hash no longer matches the dataset's current input is
    skipped as stale (the README changed since the export); so is a dataset
    that is gone. An answer that does not parse counts as failed. A later line
    for the same dataset wins. *model* names the model when a line has none.

    Raises AnswerFileError for a line that is not an answer record, and the
    errors run() raises for the schema and the resolver.
    """
    stats: Counter = Counter()
    latest: Dict[str, Dict[str, str]] = {}
    for number, line in enumerate(answers, 1):
        if not line.strip():
            continue
        try:
            record = _answer_record(line)
        except AnswerFileError as exc:
            raise AnswerFileError(f"answers line {number}: {exc}") from exc
        latest[record["accession_id"]] = record
    if not latest:
        return stats

    rows = await _load(engine, list(latest))
    by_key = {_row_key(r): r for r in rows}
    sources = {s.accession_id: s for s in rp.sources_needing_work([dict(r) for r in rows], force=True)}
    lookup = code_lookups() if codes else None
    async with engine.connect() as conn:
        for accession, record in latest.items():
            source = sources.get(accession)
            if source is None:
                stats["gone"] += 1
                continue
            if source.source_hash() != record["source_hash"]:
                stats["stale"] += 1
                continue
            try:
                profile = rp.parse_response(record["answer"], source)
            except ValueError as exc:
                stats["failed"] += 1
                log.warning("README profile %s: unusable answer: %s", accession, str(exc)[:300])
                continue
            rp.attach_codes(profile, lookup)
            _count(stats, profile)
            if out is not None:
                out.write(_review_line(source, profile))
                out.flush()
            if not dry_run:
                await _write(conn, by_key[accession]["id"], profile, source,
                             record.get("model") or model)
            stats["done"] += 1
    return stats
