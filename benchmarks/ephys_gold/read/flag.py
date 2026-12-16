#!/usr/bin/env python3
"""First reader: every catalogue dataset against every question.

    python3 flag.py --dry-run
    python3 flag.py [--limit N] [--workers 3] [--model sonnet]

Each call of `claude -p` (Claude subscription, no API key) gets the
instructions and the 44 questions with their criteria as its fixed part, and
a few dataset cards (cards.jsonl) as the message. It names, per card, the
questions the dataset might answer; judges read those pairs later. A pair not
flagged counts as not relevant.

Resumable: flagged_<model>.jsonl gets one line per dataset read, and a
dataset already in it is not read again.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
GOLD = HERE.parent
CARDS_PER_CALL = 8
THINKING_TOKENS = 4_000
CALL_TIMEOUT_SECONDS = 300
ATTEMPTS = 2
STOP_AFTER_FAILED_CALLS = 3


class FlaggingFailedError(Exception):
    """The model gave no usable answer for a call's cards."""


def call_claude(model: str, system_file: Path, cwd: str, message: str) -> dict:
    """One headless call without tools, settings, MCP servers or saved session."""
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env["MAX_THINKING_TOKENS"] = str(THINKING_TOKENS)
    try:
        done = subprocess.run(
            ["claude", "-p", "--model", model, "--system-prompt-file", str(system_file),
             "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
             "--setting-sources", "", "--no-session-persistence", "--output-format", "json"],
            input=message, capture_output=True, text=True, timeout=CALL_TIMEOUT_SECONDS, cwd=cwd, env=env)
        answer = json.loads(done.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        raise FlaggingFailedError(type(exc).__name__) from exc
    if answer.get("is_error"):
        raise FlaggingFailedError(str(answer.get("result") or answer.get("subtype"))[:300])
    return answer


def questions() -> list[dict]:
    """Frozen questions with their criteria, in file order; position + 1 is the number."""
    qs = yaml.safe_load((GOLD / "questions.yaml").read_text())["questions"]
    crit = {c["id"]: c for c in yaml.safe_load((GOLD / "criteria.yaml").read_text())["criteria"]}
    if [q["id"] for q in qs] != list(crit):
        raise SystemExit("criteria.yaml does not list the questions of questions.yaml in order")
    return [{**q, **crit[q["id"]]} for q in qs]


def fixed_part(qs: list[dict]) -> str:
    lines = []
    for number, q in enumerate(qs, 1):
        line = f"{number}. {q['question']} | relevant if: {q['relevant_if']}"
        if q.get("partially_if"):
            line += f" | partially if: {q['partially_if']}"
        lines.append(" ".join(line.split()))
    return (HERE / "FLAG_INSTRUCTIONS.md").read_text() + "\n## REQUESTS\n\n" + "\n".join(lines) + "\n"


def read_answer(text: str, accs: list[str], n: int) -> dict[str, list[int]]:
    found = {}
    for line in text.splitlines():
        match = re.match(r"\s*`?(ds\d+)`?\s*:\s*([-\d\s,]*)", line)
        if not match or match.group(1) not in accs:
            continue
        numbers = sorted({int(x) for x in re.findall(r"\d+", match.group(2))})
        if any(not 1 <= x <= n for x in numbers):
            raise FlaggingFailedError(f"unknown question number for {match.group(1)}")
        found[match.group(1)] = numbers
    missing = [acc for acc in accs if acc not in found]
    if missing:
        raise FlaggingFailedError(f"no answer line for {missing}")
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    qs = questions()
    ids = [q["id"] for q in qs]
    system = fixed_part(qs)
    card_texts = {json.loads(line)["acc"]: line.strip() for line in (HERE / "cards.jsonl").open()}
    out_path = HERE / f"flagged_{args.model}.jsonl"
    done = {json.loads(line)["acc"] for line in out_path.open()} if out_path.exists() else set()
    todo = [acc for acc in card_texts if acc not in done][:args.limit]
    calls = [todo[i:i + CARDS_PER_CALL] for i in range(0, len(todo), CARDS_PER_CALL)]
    if args.dry_run:
        size = sum(len(card_texts[a]) for a in todo)
        print(f"{len(done)} read, {len(todo)} to read in {len(calls)} calls; fixed part {len(system)} chars, "
              f"cards {size} chars; about {(size + len(system) * len(calls)) // 4} input tokens")
        return

    print(f"{len(done)} read, {len(todo)} to read in {len(calls)} calls with {args.model}", flush=True)
    failed = 0
    with tempfile.TemporaryDirectory() as empty_dir:
        system_file = Path(empty_dir) / "system.txt"
        system_file.write_text(system)

        def work(accs: list[str]) -> str:
            nonlocal failed
            if failed >= STOP_AFTER_FAILED_CALLS:
                return f"SKIPPED {accs[0]}"
            problem = None
            for _ in range(ATTEMPTS):
                try:
                    answer = call_claude(args.model, system_file, empty_dir, "\n".join(card_texts[a] for a in accs))
                    flagged = read_answer(answer.get("result") or "", accs, len(ids))
                    break
                except FlaggingFailedError as exc:
                    problem = exc
            else:
                failed += 1
                return f"FAILED {accs[0]} ({len(accs)} cards): {problem}"
            failed = 0
            with out_path.open("a") as out:
                fcntl.flock(out, fcntl.LOCK_EX)
                for acc in accs:
                    out.write(json.dumps({"acc": acc, "flagged": [ids[n - 1] for n in flagged[acc]],
                                          "model": args.model}) + "\n")
            return f"ok {accs[0]} flags={sum(map(len, flagged.values()))}"

        with ThreadPoolExecutor(args.workers) as pool:
            for line in pool.map(work, calls):
                print(line, flush=True)


if __name__ == "__main__":
    main()
