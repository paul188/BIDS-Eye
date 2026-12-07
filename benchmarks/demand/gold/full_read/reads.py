#!/usr/bin/env python3
"""What the full read has covered: which datasets were read against which requests, and the labels.

    python3.10 reads.py        # open work: pairs not read yet, flagged pairs not judged yet

Every catalogue dataset is read against every request whose answers need
reading (method mixed or judged), in two steps:

1. flag_all.py, the first reader, screens a dataset against the requests and
   flags those it might answer (flagged_<model>.jsonl). A screened pair that is
   not flagged is not relevant.
2. judge_flagged.py, a careful judge, labels every flagged pair
   (judged_flagged_<model>.jsonl); judged_top20_<model>.jsonl holds labels for
   top results of a search run that had not been flagged.

A pair that neither step covered is unread: the gold leaves it out instead of
counting it as not relevant. After a crawl the new datasets are unread for
every request; a new request is unread for the whole catalogue. flag_all.py
reads exactly the unread pairs, judge_flagged.py the flagged pairs without a
label.

judged_second_<model>.jsonl files are a second judge's check of a sample, not labels.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLD = HERE.parent
# Lines of the first run (2026-12-01) do not say which requests they were read
# against: all of these, the requests that needed reading then.
FIRST_READ_REQUESTS = tuple((HERE / "first_read_requests.txt").read_text().split())
SECOND_JUDGE_PREFIX = "judged_second_"


@dataclass
class Screened:
    """One dataset as the first reader saw it."""
    read: set[str] = field(default_factory=set)       # requests it was read against
    flagged: set[str] = field(default_factory=set)    # requests it might answer


def screened() -> dict[str, Screened]:
    """Per dataset: the requests it was read against and those flagged, from every flagged_*.jsonl."""
    out: dict[str, Screened] = {}
    for path in sorted(HERE.glob("flagged_*.jsonl")):
        for line in path.open():
            row = json.loads(line)
            seen = out.setdefault(row["acc"], Screened())
            seen.read |= set(row.get("read", FIRST_READ_REQUESTS))
            seen.flagged |= set(row["flagged"])
    return out


def judge_files() -> list[Path]:
    return [path for path in sorted(HERE.glob("judged_*.jsonl")) if not path.name.startswith(SECOND_JUDGE_PREFIX)]


def judged() -> dict[tuple[str, str], dict]:
    """(request, dataset) -> the judge's line {query, acc, label, reason, model}."""
    out: dict[tuple[str, str], dict] = {}
    for path in judge_files():
        for line in path.open():
            row = json.loads(line)
            out[(row["query"], row["acc"])] = row
    return out


def gold_labelled() -> set[tuple[str, str]]:
    """Pairs the gold judgments already label (old candidate pool, review)."""
    return {(row["query"], row["acc"]) for row in map(json.loads, (GOLD / "judgments.jsonl").open())}


def unread_requests(seen: dict[str, Screened], acc: str, requests: list[str]) -> list[str]:
    """The requests, in the given order, that the dataset has not been read against."""
    read = seen[acc].read if acc in seen else set()
    return [query for query in requests if query not in read]


def open_flags(seen: dict[str, Screened], labelled: set[tuple[str, str]]) -> dict[str, list[str]]:
    """Per request: flagged datasets that no judge has labelled."""
    todo: dict[str, list[str]] = {}
    for acc, row in seen.items():
        for query in row.flagged:
            if (query, acc) not in labelled:
                todo.setdefault(query, []).append(acc)
    return {query: sorted(accs) for query, accs in sorted(todo.items())}


def main() -> None:
    import flag_all
    lib, _, spec = flag_all.load_pipeline()
    datasets, _ = lib.load()
    requests = [r["id"] for r in flag_all.requests_to_read(spec)]
    seen = screened()
    unread: dict[str, int] = {}
    for acc in datasets:
        for query in unread_requests(seen, acc, requests):
            unread[query] = unread.get(query, 0) + 1
    flags = open_flags(seen, gold_labelled() | set(judged()))
    print(f"catalogue: {len(datasets)} datasets, {len(requests)} requests that need reading")
    print(f"not read yet (flag_all.py): {sum(unread.values())} pairs")
    for query, n in sorted(unread.items()):
        print(f"  {n:5} {query}")
    print(f"flagged, not judged yet (judge_flagged.py): {sum(map(len, flags.values()))} pairs")
    for query, accs in flags.items():
        print(f"  {len(accs):5} {query}")


if __name__ == "__main__":
    main()
