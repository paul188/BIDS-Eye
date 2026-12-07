#!/usr/bin/env python3
"""Judge every pair the first reader flagged, blind to the other judge.

    python3 judge.py --model sonnet [--limit N] [--workers 3] [--dry-run]
    python3 judge.py --model opus

Each call of `claude -p` (Claude subscription) gets the instructions and one
question as its fixed part, and a few cards of datasets flagged for it (cards_judge.jsonl: the card plus
the files checked on OpenNeuro, fetch_files.py).
Writes judged_<model>.jsonl; a pair that already has a line is skipped.
Neither judge sees the other's labels or any search engine's results.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import flag

HERE = flag.HERE
CARDS_PER_CALL = 6
LABELS = ("relevant", "partially_relevant", "not_relevant", "unsure")


def flagged_pairs() -> dict[str, list[str]]:
    """Question id -> datasets the first reader flagged for it, then those only the keyword net found."""
    pairs: dict[str, list[str]] = {}
    for line in (HERE / "flagged_sonnet.jsonl").open():
        record = json.loads(line)
        for qid in record["flagged"]:
            pairs.setdefault(qid, []).append(record["acc"])
    for line in (HERE / "net_pairs.jsonl").open():
        record = json.loads(line)
        if record["acc"] not in pairs.setdefault(record["query"], []):
            pairs[record["query"]].append(record["acc"])
    return pairs


def system_text(q: dict) -> str:
    block = {"question": q["question"], "original_request": " ".join(q["quote"].split()),
             "notes": q.get("notes") or None, "relevant_if": q["relevant_if"],
             "partially_if": q.get("partially_if") or None}
    block = {k: v for k, v in block.items() if v}
    return ((HERE / "JUDGE_INSTRUCTIONS.md").read_text()
            + "\n## REQUEST\n\n" + json.dumps(block, ensure_ascii=False, indent=1) + "\n")


def read_answer(text: str, accs: list[str]) -> dict[str, tuple[str, str]]:
    found = {}
    for line in text.splitlines():
        match = re.match(r"\s*`?(ds\d+)`?\s*:\s*(\w+)\s*\|?\s*(.*)", line)
        if match and match.group(1) in accs and match.group(2) in LABELS:
            found[match.group(1)] = (match.group(2), match.group(3).strip())
    missing = [acc for acc in accs if acc not in found]
    if missing:
        raise flag.FlaggingFailedError(f"no label for {missing}")
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, help="judge at most this many open pairs")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    flag.THINKING_TOKENS = 8_000

    qs = {q["id"]: q for q in flag.questions()}
    card_texts = {json.loads(line)["acc"]: line.strip() for line in (HERE / "cards_judge.jsonl").open()}
    out_path = HERE / f"judged_{args.model}.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["query"], r["acc"]) for r in map(json.loads, out_path.open())}
    calls, n_open = [], 0
    for qid, accs in flagged_pairs().items():
        open_accs = [a for a in accs if (qid, a) not in done]
        if args.limit is not None:
            open_accs = open_accs[:max(0, args.limit - n_open)]
        n_open += len(open_accs)
        calls += [(qid, open_accs[i:i + CARDS_PER_CALL]) for i in range(0, len(open_accs), CARDS_PER_CALL)]
    if args.dry_run:
        print(f"{len(done)} judged, {n_open} open pairs in {len(calls)} calls")
        return

    print(f"{len(done)} judged, {n_open} open pairs in {len(calls)} calls with {args.model}", flush=True)
    failed = 0
    with tempfile.TemporaryDirectory() as empty_dir:
        system_files = {}
        for qid in {qid for qid, _ in calls}:
            system_files[qid] = Path(empty_dir) / f"{qid}.txt"
            system_files[qid].write_text(system_text(qs[qid]))

        def work(call: tuple[str, list[str]]) -> str:
            nonlocal failed
            qid, accs = call
            if failed >= flag.STOP_AFTER_FAILED_CALLS:
                return f"SKIPPED {qid} {accs[0]}"
            problem = None
            for _ in range(flag.ATTEMPTS):
                try:
                    answer = flag.call_claude(args.model, system_files[qid], empty_dir,
                                              "\n".join(card_texts[a] for a in accs))
                    labels = read_answer(answer.get("result") or "", accs)
                    break
                except flag.FlaggingFailedError as exc:
                    problem = exc
            else:
                failed += 1
                return f"FAILED {qid} {accs[0]} ({len(accs)} cards): {problem}"
            failed = 0
            with out_path.open("a") as out:
                fcntl.flock(out, fcntl.LOCK_EX)
                for acc in accs:
                    out.write(json.dumps({"query": qid, "acc": acc, "label": labels[acc][0],
                                          "reason": labels[acc][1], "model": args.model},
                                         ensure_ascii=False) + "\n")
            return f"ok {qid} {accs[0]} " + " ".join(labels[a][0][:3] for a in accs)

        with ThreadPoolExecutor(args.workers) as pool:
            for line in pool.map(work, calls):
                print(line, flush=True)


if __name__ == "__main__":
    main()
