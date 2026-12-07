#!/usr/bin/env python3
"""Draw the pairs a second judge reads: a sample of the (request, dataset)
pairs of ../judgments.jsonl that an LLM judge decided.

    python3 sample.py [--size 400] [--per-request 8]

Only pairs with source `judged` or `reviewed` whose dataset is in the
catalogue (the second judge reads the database). Every request gets up to
`--per-request` pairs, taken in turn from each of its labels so rare labels
are in; the rest of the sample is spread over the remaining pairs. The order
inside a label is by a hash of the pair, so the draw repeats.

Writes sample.jsonl with `query` and `acc` only: the first judge's labels
stay out of the file the second judge works from.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SALT = "demand.gold.second_judge"
LLM_SOURCES = {"judged", "reviewed"}


def _rank(query: str, acc: str) -> str:
    return hashlib.sha256(f"{SALT}:{query}:{acc}".encode()).hexdigest()


def draw(rows: list[dict], size: int, per_request: int) -> list[tuple[str, str]]:
    by_label: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_label[r["query"]][r["label"]].append(r["acc"])
    chosen: list[tuple[str, str]] = []
    rest: list[tuple[str, str]] = []
    for query in sorted(by_label):
        queues = [sorted(accs, key=lambda a: _rank(query, a))
                  for _, accs in sorted(by_label[query].items())]
        taken = 0
        while taken < per_request and any(queues):
            for q in queues:
                if q and taken < per_request:
                    chosen.append((query, q.pop(0)))
                    taken += 1
        rest += [(query, a) for q in queues for a in q]
    rest.sort(key=lambda p: _rank(*p))
    chosen += rest[:max(0, size - len(chosen))]
    return sorted(chosen[:size])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--per-request", type=int, default=8)
    args = ap.parse_args()
    rows = [json.loads(line) for line in (HERE.parent / "judgments.jsonl").open()]
    rows = [r for r in rows if r["source"] in LLM_SOURCES and r.get("in_catalogue")]
    pairs = draw(rows, args.size, args.per_request)
    with (HERE / "sample.jsonl").open("w") as out:
        for query, acc in pairs:
            out.write(json.dumps({"query": query, "acc": acc}) + "\n")
    print(f"{len(pairs)} of {len(rows)} pairs, {len({q for q, _ in pairs})} requests -> sample.jsonl")


if __name__ == "__main__":
    main()
