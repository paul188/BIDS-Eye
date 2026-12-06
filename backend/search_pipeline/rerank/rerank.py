"""
search_pipeline/rerank/rerank.py
--------------------------------
LLM re-ranking of the first result candidates.

The SQL search finds candidates; this step reads them. For a new question the
top RERANK_CANDIDATES datasets (in the order the SQL ranking gives) are shown
to an LLM together with the question, each as its profile
(services/indexing/readme_profile.py), or name, study fields and README opening when no
profile exists yet, plus its modalities, tasks and size. Facts beyond that
are added only where they can decide something (Context), to keep the prompt
short (~3,000 input tokens per call of 20):
    every candidate     the file settings the question asks about ("Manufacturer")
    uncertain-tier rows what the search could not confirm, the participants.tsv
                        columns, the kinds of files and its own paper's title;
                        the abstract too when the dataset's own text is thin
The question comes with the conditions the search applied, as the filter chips
name them. The model scores each one:
    3  matches every requirement of the question
    2  matches the main requirement; a secondary one is not stated
    1  related, but misses a requirement
    0  does not match

The result order then becomes
    judged 3, 2, 1 (best first; ties keep the SQL order)
    → datasets beyond the candidate window, in SQL order
    → judged 0
Nothing is removed: a wrong judgement can cost a position, never a result.
With RERANK_HIDE_UNSURE on, a result of the uncertain tier judged 0 is left
out: the search was not sure of it either. A confirmed result never is; the
model sees a summary and missed 203 relevant ones confirmed by their records
(female only, scanner make, MRIQC; gold replay 2026-12-05).
The judgement is made once per question and cached with the query, so later
pages reuse it.

Re-ranking is skipped when the user asked for an order or a top N, when the
question returned the fallback sample, when there is nothing to reorder, and
whenever the model fails or is slower than RERANK_TIMEOUT_SECONDS.

Off unless RERANK_ENABLED is "true": the step sends candidate descriptions
(public catalogue metadata) to the models of profile rerank (Gemini by
default), which needs an explicit decision.

Config (env):
  RERANK_ENABLED          "true" turns it on (default off)
  RERANK_HIDE_UNSURE      "true" leaves out uncertain-tier results judged 0 (default off)
  RERANK_CONFIRMED        "true" judges confirmed results too, to reorder them (default
                          off: only the uncertain tier's, about a fifth of the tokens)
  RERANK_MODEL            models, comma-separated, in order (default: profile
                          rerank in backend/llm/llm_config.yaml)
  RERANK_THINKING         thinking level (default: that profile's, low)
  RERANK_CANDIDATES       how many datasets are judged (default 40)
  RERANK_BATCH            datasets per model call; calls run in parallel (default 20)
  RERANK_TIMEOUT_SECONDS  wall-clock limit for the whole step (default 20)
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from config.settings import settings_obj
from contracts.rerank import RerankOrder
from services.database_stats.database_stats import database_stats
from services.schema.tables import datasets as _datasets
from services.sources import dataset_text, file_metadata, papers, participants
from services.sources.dataset_text import Part
from services.switches import Switch
from search_pipeline.compile import optional_columns

log = logging.getLogger(__name__)

PROFILE_COLUMN = "llm_profile"
README_EXCERPT_CHARS = 700

RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "score": {"type": "integer", "enum": [0, 1, 2, 3]},
                },
                "required": ["n", "score"],
            },
        }
    },
    "required": ["judgments"],
}

SYSTEM_PROMPT = """\
You judge search results in a catalogue of open neuroimaging datasets. You are
strict about what the question requires and fair about what a short dataset
description can show."""

_INSTRUCTIONS = """\
Question: {question}
{interpretation}
Score every dataset below against the question:
  3  matches every requirement of the question
  2  matches the main requirement; a secondary requirement is not stated either way
  1  related to the question, but clearly misses a requirement
  0  does not match the question
The main requirement is what the question is about (a condition, a topic, a
task, a population). Modalities, tasks and sizes listed for a dataset are
facts from its files; the description is what the uploader wrote, summarised.
A condition that a dataset only excluded, measured with a questionnaire, or
mentions as background does not make it a dataset about that condition.
"Recorded" lists settings from the dataset's file metadata.
"Search could not confirm" names the requirement the search was unsure of:
decide it from all of the dataset's lines (participants.tsv columns are what
was measured per participant, file kinds the files it ships, the paper its own
publication), and score 0 only when a line shows the dataset does not meet it.
What no line can show (ages, when no age column is listed) is not stated, not
missed: judge the dataset on the rest.

Answer with JSON: {{"judgments": [{{"n": 1, "score": 3}}, ...]}}, one entry per dataset.

Datasets
========
{candidates}"""


@dataclass
class Context:
    """What the search applied and knows, beyond the question (search_runner.rerank_once)."""
    requirements: List[str] = field(default_factory=list)   # the conditions, as the chips name them
    sidecar_keys: List[str] = field(default_factory=list)   # file settings the conditions compare
    unsure: Dict[str, str] = field(default_factory=dict)    # dataset id → what the search could not confirm


@dataclass
class Facts:
    """The facts of one candidate beyond its card, chosen by Context."""
    settings: Dict[str, List[str]] = field(default_factory=dict)   # sidecar key → recorded values
    unsure: Optional[str] = None
    columns: List[str] = field(default_factory=list)      # participants.tsv, column_stems()
    file_kinds: List[str] = field(default_factory=list)
    paper_title: Optional[str] = None
    paper_abstract: Optional[str] = None


@dataclass
class RerankResult:
    ordered_ids: List[str] = field(default_factory=list)   # judged 3, 2, 1
    demoted_ids: List[str] = field(default_factory=list)   # judged 0
    scores: Dict[str, int] = field(default_factory=dict)
    unsure_rejected: List[str] = field(default_factory=list)  # judged 0, in the uncertain tier


def settings() -> Dict[str, Any]:
    # Models, thinking level and per-call timeouts are in profile rerank of
    # llm_config.yaml; RERANK_MODEL / RERANK_THINKING override them.
    models = settings_obj.rerank.RERANK_MODEL
    return {
        "enabled": Switch.RERANK_ENABLED.is_on(),
        "models": [m.strip() for m in models.split(",") if m.strip()],
        "thinking": settings_obj.rerank.RERANK_THINKING,
        "candidates": max(2, settings_obj.rerank.RERANK_CANDIDATES),
        "batch": max(1, settings_obj.rerank.RERANK_BATCH),
        "timeout": settings_obj.rerank.RERANK_TIMEOUT_SECONDS,
    }


def should_rerank(apply_relevance: bool, total: int, is_fallback: bool) -> bool:
    if not settings()["enabled"] or is_fallback or not apply_relevance or total < 2:
        return False
    from llm_client import profile_available
    return profile_available("rerank")


# ── Candidate descriptions ────────────────────────────────────────────────────

def _details_sql() -> str:
    cols = ["d.id", "d.accession_id", "d.name"]
    for column in ("dx_status", "study_domain", "study_design", "age_min", "age_max", "size_bytes"):
        if optional_columns.usable(database_stats.coverage, column):
            cols.append(f"d.{column}")
    cols.append(f"d.{PROFILE_COLUMN}")
    if optional_columns.usable(database_stats.coverage, "readme_text"):
        cols.append(f"{dataset_text.start('d', Part.README, str(README_EXCERPT_CHARS))} AS readme_excerpt")
    return f"SELECT {', '.join(cols)} FROM {_datasets.name} d WHERE d.id = ANY(:ids)"


_FILES_SQL = text(file_metadata.summary(":ids", tasks=8))

_SPACE_RE = re.compile(r"\s+")


def _clip(value: Any, limit: int) -> str:
    text_value = _SPACE_RE.sub(" ", str(value or "")).strip()
    return text_value if len(text_value) <= limit else text_value[: limit - 1] + "…"


COLUMN_STEMS = 15        # participants.tsv columns shown per dataset
FILE_KINDS = 20          # suffix codes shown per dataset
SETTING_VALUES = 5       # recorded values shown per sidecar key
ABSTRACT_CHARS = 300
THIN_TEXT_CHARS = 250    # a profile shorter than this is thin: the abstract is shown
CHIP_VALUES = 6          # values a condition's label leaves out, listed for the judge
_STEM_RE = re.compile(r"[-_ .]")


def column_stems(names: Sequence[str], limit: int = COLUMN_STEMS) -> List[str]:
    """participants.tsv column names, one per stem: "BDI-pre", "BDI-post" → "BDI";
    names the importer added (leading "_") left out."""
    stems: Dict[str, str] = {}
    for name in sorted(names, key=str.lower):
        if not name or name.startswith("_"):
            continue
        stem = _STEM_RE.split(name, 1)[0] or name
        stems.setdefault(stem.lower(), stem)
    out = list(stems.values())
    return out[:limit] + (["…"] if len(out) > limit else [])


def describe(row: Dict[str, Any], files: Optional[Dict[str, Any]],
             facts: Optional[Facts] = None) -> str:
    """One candidate as the model sees it."""
    lines = [f"Name: {_clip(row.get('name'), 160)}"]
    profile = row.get(PROFILE_COLUMN)
    if profile:
        lines.append(f"Description: {_clip(profile, 900)}")
    else:
        for key, label in (("dx_status", "Diagnosis field"), ("study_domain", "Study domain"),
                           ("study_design", "Study design")):
            if row.get(key):
                lines.append(f"{label}: {_clip(row[key], 160)}")
        if row.get("readme_excerpt"):
            lines.append(f"README opening: {_clip(row['readme_excerpt'], README_EXCERPT_CHARS)}")
    if files:
        if files.get("datatypes"):
            lines.append("Modalities: " + ", ".join(sorted(files["datatypes"])))
        if files.get("tasks"):
            lines.append("Tasks: " + ", ".join(files["tasks"]))
        if files.get("subjects"):
            lines.append(f"Subjects: {files['subjects']}")
    if row.get("age_min") is not None and row.get("age_max") is not None:
        lines.append(f"Ages: {row['age_min']:g}–{row['age_max']:g}")
    if facts:
        if facts.settings:
            lines.append("Recorded: " + _clip("; ".join(
                f"{key} {', '.join(values)}" for key, values in facts.settings.items()), 300))
        if facts.unsure:
            lines.append(f"Search could not confirm: {_clip(facts.unsure, 200)}")
        if facts.columns:
            lines.append("participants.tsv columns: " + _clip(", ".join(facts.columns), 200))
        if facts.file_kinds:
            lines.append("File kinds: " + _clip(", ".join(facts.file_kinds), 250))
        if facts.paper_title:
            paper = _clip(facts.paper_title, 200)
            if facts.paper_abstract:
                paper += " — " + _clip(facts.paper_abstract, ABSTRACT_CHARS)
            lines.append(f"Own paper: {paper}")
    return "\n".join(lines)


async def load_facts(session: Any, ids: List[str], rows: Dict[str, Dict[str, Any]],
                     context: Context) -> Dict[str, Facts]:
    """Facts by dataset id, as *context* asks for them (see the module text)."""
    facts = {cid: Facts(unsure=context.unsure.get(cid)) for cid in ids}
    uuids = [UUID(cid) for cid in ids]
    if context.sidecar_keys:
        found = await session.execute(text(file_metadata.recorded_settings(":ids", ":keys", SETTING_VALUES)),
                                      {"ids": uuids, "keys": list(context.sidecar_keys)})
        for r in found.mappings().all():
            facts[str(r["dataset_id"])].settings[r["key"]] = list(r["vals"] or [])
    unsure = [UUID(cid) for cid in ids if cid in context.unsure]
    if unsure:
        for r in (await session.execute(text(participants.column_names(":ids")), {"ids": unsure})).mappings().all():
            facts[str(r["dataset_id"])].columns = column_stems(r["columns"] or [])
        for r in (await session.execute(text(file_metadata.file_kinds(":ids")), {"ids": unsure})).mappings().all():
            kinds = sorted(r["suffixes"] or [])
            facts[str(r["dataset_id"])].file_kinds = kinds[:FILE_KINDS] + (["…"] if len(kinds) > FILE_KINDS else [])
        for r in (await session.execute(text(papers.primary_paper_text(":ids", ABSTRACT_CHARS + 50)),
                                        {"ids": unsure})).mappings().all():
            cid = str(r["dataset_id"])
            facts[cid].paper_title = r["title"]
            if len(rows.get(cid, {}).get(PROFILE_COLUMN) or "") < THIN_TEXT_CHARS:
                facts[cid].paper_abstract = r["abstract"]
    return facts


def build_prompt(question: str, interpretation: Optional[str], descriptions: Sequence[str]) -> str:
    blocks = [f"[{n}]\n{desc}" for n, desc in enumerate(descriptions, start=1)]
    return _INSTRUCTIONS.format(
        question=question.strip(),
        interpretation=(f"Read as: {interpretation.strip()}\n" if interpretation else ""),
        candidates="\n\n".join(blocks),
    )


def parse_scores(raw: str, count: int) -> Dict[int, int]:
    """{position (1-based): score}; entries out of range or malformed are dropped."""
    data = json.loads(raw or "")
    items = data.get("judgments") if isinstance(data, dict) else data
    scores: Dict[int, int] = {}
    for item in items or []:
        try:
            n, score = int(item["n"]), int(item["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= n <= count and 0 <= score <= 3:
            scores[n] = score
    return scores


def order_from_scores(candidate_ids: Sequence[str], scores: Dict[str, int],
                      unsure: Sequence[str] = ()) -> RerankResult:
    """Judged 3, 2, 1 first (SQL order breaks ties); judged 0 to the end.

    *unsure*: the candidates of the uncertain tier; those judged 0 are also
    unsure_rejected."""
    position = {cid: i for i, cid in enumerate(candidate_ids)}
    judged = [cid for cid in candidate_ids if cid in scores]
    ordered = sorted((cid for cid in judged if scores[cid] > 0),
                     key=lambda cid: (-scores[cid], position[cid]))
    demoted = [cid for cid in judged if scores[cid] == 0]
    unsure_set = set(unsure)
    return RerankResult(ordered_ids=ordered, demoted_ids=demoted,
                        scores={cid: scores[cid] for cid in judged},
                        unsure_rejected=[cid for cid in demoted if cid in unsure_set])


def page_order(result: RerankResult) -> RerankOrder:
    """What every page applies of *result*: the uncertain rows judged 0 are
    left out with RERANK_HIDE_UNSURE, else only demoted."""
    if not (Switch.RERANK_HIDE_UNSURE.is_on() and result.unsure_rejected):
        return RerankOrder(ordered=result.ordered_ids, demoted=result.demoted_ids)
    hidden = set(result.unsure_rejected)
    return RerankOrder(ordered=result.ordered_ids,
                       demoted=[cid for cid in result.demoted_ids if cid not in hidden],
                       hidden=result.unsure_rejected)


# ── The step ──────────────────────────────────────────────────────────────────

def _judge_batch(question: str, interpretation: Optional[str], descriptions: List[str],
                 cfg: Dict[str, Any]) -> Dict[int, int]:
    from llm_client import llm_generate

    raw = llm_generate(
        build_prompt(question, interpretation, descriptions),
        system=SYSTEM_PROMPT,
        profile="rerank",
        models=cfg["models"],
        json_schema=RESPONSE_SCHEMA,
        thinking_level=cfg["thinking"],
    )
    return parse_scores(raw, len(descriptions))


async def rerank_candidates(
    session: Any,
    candidate_ids: Sequence[Any],
    question: str,
    interpretation: Optional[str] = None,
    context: Optional[Context] = None,
) -> Optional[RerankResult]:
    """Judge *candidate_ids* (already in SQL order); None when the step could not run.

    *context*: what the search applied and knows (Context)."""
    context = context or Context()
    cfg = settings()
    ids = [str(cid) for cid in candidate_ids][: cfg["candidates"]]
    if not ids:   # one is enough: a judged 0 can hide it (RERANK_HIDE_UNSURE)
        return None
    uuids = [UUID(cid) for cid in ids]
    # In a savepoint: a failed read must not abort the search's transaction
    # (a rollback of all of it would also undo its limits).
    try:
        async with session.begin_nested():
            rows = (await session.execute(text(_details_sql()), {"ids": uuids})).mappings().all()
            files = (await session.execute(_FILES_SQL, {"ids": uuids})).mappings().all()
            by_id = {str(r["id"]): dict(r) for r in rows}
            ids = [cid for cid in ids if cid in by_id]
            facts = await load_facts(session, ids, by_id, context)
    except SQLAlchemyError as exc:
        log.warning("Re-ranking skipped: could not load candidates (%s)", exc)
        return None
    files_by_id = {str(f["dataset_id"]): dict(f) for f in files}
    descriptions = [describe(by_id[cid], files_by_id.get(cid), facts.get(cid)) for cid in ids]
    if context.requirements:
        applied = "Conditions the search applied:\n" + "\n".join(f"- {r}" for r in context.requirements)
        interpretation = f"{interpretation.strip()}\n{applied}" if interpretation else applied

    batches = [list(range(i, min(i + cfg["batch"], len(ids)))) for i in range(0, len(ids), cfg["batch"])]

    async def run(batch: List[int]) -> Dict[str, int]:
        scores = await asyncio.to_thread(
            _judge_batch, question, interpretation, [descriptions[i] for i in batch], cfg
        )
        return {ids[batch[n - 1]]: score for n, score in scores.items()}

    try:
        results = await asyncio.wait_for(
            asyncio.gather(*(run(b) for b in batches), return_exceptions=True),
            timeout=cfg["timeout"],
        )
    except asyncio.TimeoutError:
        log.warning("Re-ranking skipped: no answer within %.0f s", cfg["timeout"])
        return None
    from llm_client import LLMAllFailedError

    scores: Dict[str, int] = {}
    for result in results:
        if isinstance(result, LLMAllFailedError):  # the model could not be asked
            log.warning("Re-ranking batch failed: %s", str(result)[:300])
            continue
        if isinstance(result, BaseException):  # a bug, or a cancelled batch
            raise result
        scores.update(result)
    if not scores:
        return None
    ranked = order_from_scores(ids, scores, [cid for cid in ids if cid in context.unsure])
    log.info("Re-ranked %d of %d candidates: %s", len(scores), len(ids),
             dict(sorted(_count(scores.values()).items(), reverse=True)))
    return ranked


def _count(values) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return out
