#!/usr/bin/env python3
"""Careful judge for the pairs flag_all.py flagged and nobody has read yet.

    python3.10 judge_flagged.py --dry-run
    python3.10 judge_flagged.py [--limit N] [--workers 3] [--model sonnet]

A pair is open when a flagged_*.jsonl names it and neither ../judgments.jsonl
nor a judge file here labels it (reads.py). Calls `claude -p` like flag_all.py (Claude subscription),
each call starting empty: the instructions, one request and a few cards of
datasets flagged for it.

Writes judged_flagged_<model>.jsonl here. The gold files are not touched.
Resumable: a pair that already has a line is skipped.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path

import flag_all
import reads

CARDS_PER_CALL = 6
THINKING_TOKENS = 8_000
ATTEMPTS = 3
STOP_AFTER_FAILED_CALLS = 3


class Label(str, Enum):
    RELEVANT = "relevant"
    PARTIALLY_RELEVANT = "partially_relevant"
    NOT_RELEVANT = "not_relevant"
    UNSURE = "unsure"


ANSWER_LINE = re.compile(rf"^\s*(ds\d+)\s*:\s*({'|'.join(label.value for label in Label)})\s*\|\s*(.+?)\s*$")


class JudgingFailedError(Exception):
    """The model gave no usable answer for a call's cards."""


def open_pairs() -> dict[str, list[str]]:
    """Per request: flagged datasets without a label in the gold judgments or in any judge file."""
    return reads.open_flags(reads.screened(), reads.gold_labelled() | set(reads.judged()))


def listed_pairs(pairs_file: Path, out_path: Path) -> dict[str, list[str]]:
    """Per request: the datasets of a pairs file that have no line in our output yet."""
    done = set()
    if out_path.exists():
        done = {(j["query"], j["acc"]) for j in map(json.loads, out_path.open())}
    todo: dict[str, set[str]] = {}
    for line in pairs_file.open():
        pair = json.loads(line)
        if (pair["query"], pair["acc"]) not in done:
            todo.setdefault(pair["query"], set()).add(pair["acc"])
    return {query: sorted(accs) for query, accs in sorted(todo.items())}


def system_text(request: dict) -> str:
    block = {"question": request["question"], "original_request": request["quote"],
             "relevant_if": request["relevant_if"]}
    if request.get("partially_if"):
        block["partially_if"] = request["partially_if"]
    return ((flag_all.HERE / "JUDGE_FLAGGED_INSTRUCTIONS.md").read_text()
            + "\n## REQUEST\n\n" + json.dumps(block, ensure_ascii=False, indent=1) + "\n")


def read_answer(text: str, accs: list[str]) -> dict[str, tuple[str, str]]:
    found = {}
    for line in text.splitlines():
        match = ANSWER_LINE.match(line)
        if match and match.group(1) in accs:
            found[match.group(1)] = (match.group(2), match.group(3))
    missing = [acc for acc in accs if acc not in found]
    if missing:
        raise JudgingFailedError(f"no answer line for {missing}")
    return found


def judge_cards(model: str, system_file: Path, cwd: str, accs: list[str],
                card_texts: dict[str, str], thinking_tokens: int) -> tuple[dict, dict]:
    message = "\n".join(card_texts[acc] for acc in accs)
    for _ in range(ATTEMPTS):
        try:
            answer = flag_all.call_claude(model, system_file, cwd, message, thinking_tokens)
            usage = answer.get("usage") or {}
            tokens = {"input": usage.get("input_tokens", 0)
                      + usage.get("cache_creation_input_tokens", 0)
                      + usage.get("cache_read_input_tokens", 0),
                      "output": usage.get("output_tokens", 0)}
            return read_answer(answer.get("result") or "", accs), tokens
        except (flag_all.FlaggingFailedError, JudgingFailedError) as exc:
            problem = exc
    raise JudgingFailedError(str(problem))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=flag_all.MODEL)
    ap.add_argument("--limit", type=int, help="judge at most this many open pairs")
    ap.add_argument("--skip", nargs="*", default=[], help="request ids to leave open")
    ap.add_argument("--pairs-file", type=Path,
                    help="judge these pairs (jsonl with query and acc), whatever labels they have elsewhere")
    ap.add_argument("--out", help="output file name in this folder (default judged_flagged_<model>.jsonl)")
    ap.add_argument("--cards-per-call", type=int, default=CARDS_PER_CALL)
    ap.add_argument("--thinking-tokens", type=int, default=THINKING_TOKENS)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="print the open pairs per request, call nothing")
    args = ap.parse_args()

    lib, cards, spec = flag_all.load_pipeline()
    datasets, _ = lib.load()
    requests = {r["id"]: r for r in flag_all.requests_to_read(spec)}
    out_path = flag_all.HERE / (args.out or f"judged_flagged_{args.model}.jsonl")
    if args.pairs_file:
        todo = listed_pairs(args.pairs_file, out_path)
    else:
        todo = open_pairs()
    todo = {query: accs for query, accs in todo.items() if query not in args.skip}

    calls: list[tuple[str, list[str]]] = []
    budget = args.limit if args.limit is not None else sum(map(len, todo.values()))
    for query, accs in todo.items():
        accs = accs[:budget]
        budget -= len(accs)
        calls += [(query, accs[i:i + args.cards_per_call]) for i in range(0, len(accs), args.cards_per_call)]
    n_pairs = sum(len(accs) for _, accs in calls)

    if args.dry_run:
        for query, accs in todo.items():
            print(f"{len(accs):4} {query}")
        print(f"open pairs: {sum(map(len, todo.values()))}; this run: {n_pairs} pairs in {len(calls)} calls")
        return

    card_texts = {acc: flag_all.dataset_card(cards, datasets, acc) for _, accs in calls for acc in accs}
    print(f"{n_pairs} pairs in {len(calls)} calls with {args.model}", flush=True)
    spent = {"input": 0, "output": 0}
    failed = 0
    with tempfile.TemporaryDirectory() as empty_dir:
        system_files = {}
        for query in {query for query, _ in calls}:
            system_files[query] = Path(empty_dir) / f"{query}.txt"
            system_files[query].write_text(system_text(requests[query]))

        def work(call: tuple[str, list[str]]) -> tuple[str, dict]:
            query, accs = call
            if failed >= STOP_AFTER_FAILED_CALLS:
                return f"SKIPPED {query}", {}
            try:
                labels, tokens = judge_cards(args.model, system_files[query], empty_dir, accs,
                                             card_texts, args.thinking_tokens)
            except JudgingFailedError as exc:
                return f"FAILED {query} ({len(accs)} cards): {exc}", {}
            with out_path.open("a") as out:
                fcntl.flock(out, fcntl.LOCK_EX)
                for acc in accs:
                    out.write(json.dumps({"query": query, "acc": acc, "label": labels[acc][0],
                                          "reason": labels[acc][1], "model": args.model},
                                         ensure_ascii=False) + "\n")
            # Progress without labels, so a watching session stays blind.
            return f"ok {query} cards={len(accs)} in={tokens['input']} out={tokens['output']}", tokens

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for message, tokens in pool.map(work, calls):
                failed += message.startswith("FAILED")
                for key, value in tokens.items():
                    spent[key] += value
                print(message, flush=True)
    print(f"finished; {failed} calls failed (run again to retry them); tokens this run: {spent}")


if __name__ == "__main__":
    main()
