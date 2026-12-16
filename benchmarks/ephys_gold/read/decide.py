#!/usr/bin/env python3
"""Decide the pairs where the two judges disagree (or both said unsure), then build the labels.

    python3 decide.py [--model opus] [--limit N] [--workers 3] [--dry-run]
    python3 decide.py --merge

The decider (Opus, in a fresh call) reads the card and both
judges' labels and reasons under the names A and B; which judge is A is fixed
per pair by a hash, so the decider cannot learn a model's habits from the
name. It sees no search engine's results.
Writes decided.jsonl; a pair that already has a line is skipped.
--merge writes ../labels.jsonl: one line per judged pair, the agreed label or
the decided one. Pairs nobody flagged are not listed (not relevant).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import flag
import judge

HERE = flag.HERE
JUDGES = ("sonnet", "opus")
CARDS_PER_CALL = 4


def judged(model: str) -> dict[tuple[str, str], dict]:
    return {(r["query"], r["acc"]): r for r in map(json.loads, (HERE / f"judged_{model}.jsonl").open())}


def to_decide(first: dict, second: dict) -> list[tuple[str, str]]:
    """Pairs both judges labelled, with different labels or both unsure."""
    return [k for k in first if k in second
            and (first[k]["label"] != second[k]["label"] or first[k]["label"] == "unsure")]


def judge_order(pair: tuple[str, str]) -> tuple[str, str]:
    """Which judge is shown as A: fixed per pair by a hash of the pair."""
    flip = hashlib.sha256("|".join(pair).encode()).digest()[0] % 2
    return JUDGES[::-1] if flip else JUDGES


def block(card: str, pair: tuple[str, str], labels: dict[str, dict]) -> str:
    a, b = judge_order(pair)
    return "\n".join([card,
                      f"judge A: {labels[a][pair]['label']} | {labels[a][pair]['reason']}",
                      f"judge B: {labels[b][pair]['label']} | {labels[b][pair]['reason']}"])


def merge(labels: dict[str, dict]) -> None:
    decided = {}
    if (HERE / "decided.jsonl").exists():
        decided = {(r["query"], r["acc"]): r for r in map(json.loads, (HERE / "decided.jsonl").open())}
    first, second = (labels[m] for m in JUDGES)
    one_judge = set(first) ^ set(second)
    if one_judge:
        raise SystemExit(f"{len(one_judge)} pairs are judged by one judge only; finish judge.py first")
    missing = [k for k in to_decide(first, second) if k not in decided]
    if missing:
        raise SystemExit(f"{len(missing)} disagreements not decided yet; run decide.py first")
    out = []
    for pair in sorted(first):
        if pair in decided:
            row = {"label": decided[pair]["label"], "by": "decider", "reason": decided[pair]["reason"]}
        else:
            row = {"label": first[pair]["label"], "by": "both judges", "reason": first[pair]["reason"]}
        out.append({"query": pair[0], "acc": pair[1], **row,
                    **{m: labels[m][pair]["label"] for m in JUDGES}})
    with (HERE.parent / "labels.jsonl").open("w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} labels to labels.jsonl ({len(decided)} decided)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="opus")
    ap.add_argument("--limit", type=int, help="decide at most this many open pairs")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    labels = {m: judged(m) for m in JUDGES}
    if args.merge:
        merge(labels)
        return
    flag.THINKING_TOKENS = 16_000

    qs = {q["id"]: q for q in flag.questions()}
    card_texts = {json.loads(line)["acc"]: line.strip() for line in (HERE / "cards_judge.jsonl").open()}
    out_path = HERE / "decided.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["query"], r["acc"]) for r in map(json.loads, out_path.open())}
    by_query: dict[str, list[str]] = {}
    for qid, acc in to_decide(labels[JUDGES[0]], labels[JUDGES[1]]):
        if (qid, acc) not in done:
            by_query.setdefault(qid, []).append(acc)
    calls, n_open = [], 0
    for qid, accs in by_query.items():
        if args.limit is not None:
            accs = accs[:max(0, args.limit - n_open)]
        n_open += len(accs)
        calls += [(qid, accs[i:i + CARDS_PER_CALL]) for i in range(0, len(accs), CARDS_PER_CALL)]
    print(f"{len(done)} decided, {n_open} open pairs in {len(calls)} calls with {args.model}", flush=True)
    if args.dry_run:
        return

    failed = 0
    with tempfile.TemporaryDirectory() as empty_dir:
        system_files = {}
        for qid in {qid for qid, _ in calls}:
            system_files[qid] = Path(empty_dir) / f"{qid}.txt"
            system_files[qid].write_text(judge.system_text(qs[qid]).replace(
                (HERE / "JUDGE_INSTRUCTIONS.md").read_text(), (HERE / "DECIDE_INSTRUCTIONS.md").read_text()))

        def work(call: tuple[str, list[str]]) -> str:
            nonlocal failed
            qid, accs = call
            if failed >= flag.STOP_AFTER_FAILED_CALLS:
                return f"SKIPPED {qid} {accs[0]}"
            message = "\n\n".join(block(card_texts[a], (qid, a), labels) for a in accs)
            problem = None
            for _ in range(flag.ATTEMPTS):
                try:
                    answer = flag.call_claude(args.model, system_files[qid], empty_dir, message)
                    found = judge.read_answer(answer.get("result") or "", accs)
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
                    a, b = judge_order((qid, acc))
                    out.write(json.dumps({"query": qid, "acc": acc, "label": found[acc][0],
                                          "reason": found[acc][1], "model": args.model,
                                          "judge_a": a, "judge_b": b}, ensure_ascii=False) + "\n")
            return f"ok {qid} {accs[0]} " + " ".join(found[a][0][:3] for a in accs)

        with ThreadPoolExecutor(args.workers) as pool:
            for line in pool.map(work, calls):
                print(line, flush=True)


if __name__ == "__main__":
    main()
