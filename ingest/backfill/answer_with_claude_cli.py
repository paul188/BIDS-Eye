#!/usr/bin/env python3
"""Answer exported prompts with the Claude of the signed-in Claude Code session.

    python ingest/backfill/answer_with_claude_cli.py prompts.jsonl answers.jsonl
    python ingest/backfill/answer_with_claude_cli.py prompts.jsonl answers.jsonl --limit 50 --workers 3

Reads the lines that `extract_readme_profiles.py --export` writes (accession_id,
source_hash, system, prompt, schema), calls `claude -p` once per line, and
appends {accession_id, source_hash, answer, model, usage} to the answers file,
which `extract_readme_profiles.py --import` stores. Runs on the Claude
subscription: ANTHROPIC_API_KEY is removed from the calls' environment.

Resumable: a line whose accession_id and source_hash are already answered is
skipped. Stops after three failed calls in a row, because a usage limit fails
every call; run it again in the next window.

The schema goes into the message, not --json-schema: in a trial that option
made a second turn and 7,000 output tokens for one dataset. An answer that is
not a JSON object is asked again once; the import's parser does the real check.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, Tuple

MODEL = "sonnet"
THINKING_TOKENS = 4_000
ATTEMPTS = 2
CALL_TIMEOUT_SECONDS = 300
STOP_AFTER_FAILED_IN_A_ROW = 3
USAGE_KEYS = {"input": "input_tokens", "cache_write": "cache_creation_input_tokens",
              "cache_read": "cache_read_input_tokens", "output": "output_tokens"}


class ClaudeCallError(Exception):
    """`claude -p` gave no usable answer."""


def call_claude(model: str, system_file: Path, cwd: str, message: str, thinking_tokens: int) -> dict:
    """One headless call with no tools, settings, MCP servers or saved session;
    returns the JSON that `claude -p --output-format json` prints."""
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}  # subscription, not a paid key
    env["MAX_THINKING_TOKENS"] = str(thinking_tokens)
    try:
        done = subprocess.run(
            ["claude", "-p", "--model", model, "--system-prompt-file", str(system_file),
             "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
             "--setting-sources", "", "--no-session-persistence", "--output-format", "json"],
            input=message, capture_output=True, text=True, timeout=CALL_TIMEOUT_SECONDS, cwd=cwd, env=env)
        answer = json.loads(done.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        raise ClaudeCallError(f"{type(exc).__name__}") from exc
    if answer.get("is_error"):
        raise ClaudeCallError(str(answer.get("result") or answer.get("subtype"))[:300])
    return answer


def usage_of(answer: dict) -> Dict[str, int]:
    usage = answer.get("usage") or {}
    return {name: int(usage.get(key) or 0) for name, key in USAGE_KEYS.items()}


def model_of(answer: dict, fallback: str) -> str:
    """The full model id that wrote the answer (the alias when not reported)."""
    models = answer.get("modelUsage") or {}
    if not models:
        return fallback
    return max(models, key=lambda name: (models[name] or {}).get("outputTokens", 0))


def json_object_text(text: str) -> str:
    """The JSON object in *text*, without a Markdown fence or words around it.
    Raises ClaudeCallError when there is none."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ClaudeCallError("answer has no JSON object")
    candidate = text[start:end + 1]
    try:
        if isinstance(json.loads(candidate), dict):
            return candidate
    except json.JSONDecodeError as exc:
        raise ClaudeCallError(f"answer is not JSON: {exc}") from exc
    raise ClaudeCallError("answer is not a JSON object")


def message_for(item: dict) -> str:
    schema = json.dumps(item["schema"], ensure_ascii=False, separators=(",", ":"))
    return (f"JSON schema of the answer:\n{schema}\n\n{item['prompt']}\n\n"
            "Answer with the JSON object only.")


def answered(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    for line in path.open():
        if line.strip():
            record = json.loads(line)
            done.add((record["accession_id"], record["source_hash"]))
    return done


def prompts(path: Path) -> Iterator[dict]:
    for line in path.open():
        if line.strip():
            yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("prompts", type=Path, help="file written by extract_readme_profiles.py --export")
    parser.add_argument("answers", type=Path, help="answers are appended here")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--thinking-tokens", type=int, default=THINKING_TOKENS,
                        help="room for the model to reason before it answers; 0 = none")
    parser.add_argument("--limit", type=int, default=0, help="answer at most this many prompts")
    parser.add_argument("--workers", type=int, default=3, help="calls at the same time")
    args = parser.parse_args()

    done = answered(args.answers)
    todo = [item for item in prompts(args.prompts)
            if (item["accession_id"], item["source_hash"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} answered, {len(todo)} to answer with {args.model}", flush=True)

    spent = dict.fromkeys(USAGE_KEYS, 0)
    state = {"failed_in_a_row": 0, "failed": 0, "ok": 0}
    lock = threading.Lock()
    with tempfile.TemporaryDirectory() as empty_dir:
        system_files: Dict[str, Path] = {}

        def system_file(text: str) -> Path:
            key = hashlib.sha256(text.encode()).hexdigest()[:16]
            with lock:
                if key not in system_files:
                    path = Path(empty_dir) / f"system-{key}.txt"
                    path.write_text(text)
                    system_files[key] = path
                return system_files[key]

        def work(item: dict) -> Tuple[str, Dict[str, int]]:
            with lock:
                if state["failed_in_a_row"] >= STOP_AFTER_FAILED_IN_A_ROW:
                    return f"SKIPPED {item['accession_id']}", {}
            problem: Exception = ClaudeCallError("no attempt")
            tokens = dict.fromkeys(USAGE_KEYS, 0)
            for _ in range(ATTEMPTS):
                try:
                    answer = call_claude(args.model, system_file(item["system"]), empty_dir,
                                         message_for(item), args.thinking_tokens)
                    for name, value in usage_of(answer).items():
                        tokens[name] += value
                    text = json_object_text(answer.get("result") or "")
                    break
                except ClaudeCallError as exc:
                    problem = exc
            else:
                with lock:
                    state["failed_in_a_row"] += 1
                    state["failed"] += 1
                return f"FAILED {item['accession_id']}: {problem}", tokens
            record = {"accession_id": item["accession_id"], "source_hash": item["source_hash"],
                      "answer": text, "model": model_of(answer, args.model), "usage": tokens}
            with lock, args.answers.open("a") as out:
                fcntl.flock(out, fcntl.LOCK_EX)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                state["failed_in_a_row"] = 0
                state["ok"] += 1
            return (f"ok {item['accession_id']} in={tokens['input']} cache_write={tokens['cache_write']} "
                    f"cache_read={tokens['cache_read']} out={tokens['output']}"), tokens

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for message, tokens in pool.map(work, todo):
                for name, value in tokens.items():
                    spent[name] += value
                print(message, flush=True)

    per = {name: round(value / state["ok"]) for name, value in spent.items()} if state["ok"] else {}
    print(f"finished: {state['ok']} answered, {state['failed']} failed (run again to retry); "
          f"tokens this run {spent}; per answered dataset {per}", flush=True)
    if state["failed_in_a_row"] >= STOP_AFTER_FAILED_IN_A_ROW:
        print(f"stopped after {STOP_AFTER_FAILED_IN_A_ROW} failed calls in a row (usage limit?)", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
