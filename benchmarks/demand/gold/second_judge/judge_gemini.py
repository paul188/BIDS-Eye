#!/usr/bin/env python3
"""Second judge for the gold answers: a Gemini model that reads the database.

    GEMINI_API_KEY=... python3 judge_gemini.py [--limit N] [--workers 4]

For every pair of sample.jsonl the model gets the request's criterion
(../requests_gold.yaml) and the accession, nothing else: no evidence card and
no label of the first judge. It looks the dataset up itself with read-only SQL
on a local copy of the catalogue (docker container, role `gold_judge`, which
may read the dataset tables only) and ends with `submit_judgment`.

Resumable: a pair that already has a line in judged_<model>.jsonl is skipped.
Each conversation (the SQL it ran, the results) is kept in the work folder.
Sends dataset text (READMEs, paper abstracts) to Google.

Calls google-genai directly: backend/llm/llm_client.py has no tool calls.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path

import yaml
from google import genai
from google.genai import types

HERE = Path(__file__).resolve().parent
GOLD = HERE.parent
TRANSCRIPTS = GOLD.parent / "work" / "gold" / "second_judge" / "transcripts"

MODEL = "gemini-3.1-pro-preview"
CONTAINER = "bidseye-prod-copy"
DB_ROLE = "gold_judge"
DB_NAME = "bids_sql"
MAX_RESULT_CHARS = 40_000
MAX_SQL_CALLS = 12
SQL_TIMEOUT_SECONDS = 45
ATTEMPTS = 4


class Label(str, Enum):
    RELEVANT = "relevant"
    PARTIALLY_RELEVANT = "partially_relevant"
    NOT_RELEVANT = "not_relevant"
    UNSURE = "unsure"


class JudgeFailedError(Exception):
    """The model gave no usable judgment for a pair."""


RUN_SQL = types.FunctionDeclaration(
    name="run_sql",
    description="Run one read-only PostgreSQL statement on the catalogue; returns CSV.",
    parameters_json_schema={
        "type": "object",
        "properties": {"sql": {"type": "string"}},
        "required": ["sql"],
    },
)
SUBMIT = types.FunctionDeclaration(
    name="submit_judgment",
    description="Give the final label for this request and dataset.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": [label.value for label in Label]},
            "reason": {"type": "string"},
        },
        "required": ["label", "reason"],
    },
)


def run_sql(sql: str, container: str) -> str:
    try:
        done = subprocess.run(
            ["docker", "exec", "-i", container, "psql", "-U", DB_ROLE, "-d", DB_NAME,
             "--csv", "-v", "ON_ERROR_STOP=1", "-f", "-"],
            input=sql, capture_output=True, text=True, timeout=SQL_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return "ERROR: the statement took too long; filter by dataset_id and aggregate."
    if done.returncode != 0:
        return "ERROR: " + done.stderr.strip()[:2000]
    text = done.stdout
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + f"\n[cut: {len(done.stdout)} characters in total]"
    return text or "(no rows)"


def _config(system: str, only_submit: bool) -> types.GenerateContentConfig:
    allowed = [SUBMIT.name] if only_submit else [RUN_SQL.name, SUBMIT.name]
    return types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=[RUN_SQL, SUBMIT])],
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
            mode="ANY", allowed_function_names=allowed)),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        # No temperature: Google advises leaving Gemini 3 at its default.
        seed=0,
    )


def _generate(client: genai.Client, model: str, contents: list, config):
    for attempt in range(ATTEMPTS):
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=config)
            if resp.candidates and resp.candidates[0].content and resp.function_calls:
                return resp
            problem = "no function call in the answer"
        except Exception as exc:  # SDK and network errors alike: retry, then give up on the pair
            problem = f"{type(exc).__name__}: {exc}"
        time.sleep(5 * 2 ** attempt)
    raise JudgeFailedError(problem)


def judge_pair(client: genai.Client, model: str, container: str, system: str,
               request: dict, acc: str) -> dict:
    task = {key: request.get(src) for key, src in (
        ("question", "question"), ("original_request", "quote"),
        ("relevant_if", "relevant_if"), ("partially_if", "partially_if"))}
    task["accession"] = acc
    contents: list = [types.Content(role="user", parts=[types.Part.from_text(
        text=json.dumps(task, ensure_ascii=False, indent=1))])]
    steps: list[dict] = []
    tokens = {"input": 0, "output": 0}
    n_sql = 0
    while True:
        resp = _generate(client, model, contents, _config(system, n_sql >= MAX_SQL_CALLS))
        usage = resp.usage_metadata
        tokens["input"] += usage.prompt_token_count or 0
        tokens["output"] += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        contents.append(resp.candidates[0].content)
        answers = []
        for call in resp.function_calls:
            args = dict(call.args or {})
            if call.name == SUBMIT.name:
                label = args.get("label")
                if label not in {item.value for item in Label}:
                    raise JudgeFailedError(f"unknown label {label!r}")
                return {"label": label, "reason": str(args.get("reason", "")).strip(),
                        "n_sql": n_sql, "tokens": tokens, "steps": steps}
            n_sql += 1
            result = run_sql(str(args.get("sql", "")), container)
            steps.append({"sql": args.get("sql"), "result": result})
            answers.append(types.Part.from_function_response(
                name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=answers))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--container", default=CONTAINER)
    ap.add_argument("--limit", type=int, help="judge at most this many open pairs")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("GEMINI_API_KEY is not set")

    system = (HERE / "SECOND_JUDGE_INSTRUCTIONS.md").read_text()
    requests = {r["id"]: r for r in yaml.safe_load((GOLD / "requests_gold.yaml").read_text())["requests"]}
    pairs = [json.loads(line) for line in (HERE / "sample.jsonl").open()]
    out_path = HERE / f"judged_{args.model}.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["query"], r["acc"]) for r in map(json.loads, out_path.open())}
    todo = [p for p in pairs if (p["query"], p["acc"]) not in done][:args.limit]
    print(f"{len(done)} done, {len(todo)} to judge with {args.model}", flush=True)
    TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
    client = genai.Client()

    def work(pair: dict) -> str:
        query, acc = pair["query"], pair["acc"]
        try:
            res = judge_pair(client, args.model, args.container, system, requests[query], acc)
        except JudgeFailedError as exc:
            return f"FAILED {query} {acc}: {exc}"
        steps = res.pop("steps")
        (TRANSCRIPTS / f"{query}__{acc}.json").write_text(
            json.dumps({"query": query, "acc": acc, "model": args.model, "steps": steps},
                       ensure_ascii=False, indent=1))
        line = {"query": query, "acc": acc, "label": res["label"], "reason": res["reason"],
                "model": args.model, "n_sql": res["n_sql"], "tokens": res["tokens"]}
        with out_path.open("a") as out:
            fcntl.flock(out, fcntl.LOCK_EX)
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
        # Progress without labels, so a watching session stays blind.
        return f"ok {query} {acc} sql={res['n_sql']} in={res['tokens']['input']} out={res['tokens']['output']}"

    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for message in pool.map(work, todo):
            failed += message.startswith("FAILED")
            print(message, flush=True)
    print(f"finished; {failed} failed (run again to retry them)")


if __name__ == "__main__":
    main()
