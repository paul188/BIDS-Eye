#!/usr/bin/env python3
"""Does the first reader flag the pairs that are already known to be answers?

    python3.10 flag_recall.py [--misses]

For the datasets the first reader read (reads.py): of the pairs ../judgments.jsonl
labels relevant or partially relevant, the share the reader flagged. A known
answer it does not flag means unread answers are missed the same way.
"""
from __future__ import annotations

import argparse
import collections
import json

import flag_all
import reads


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--misses", action="store_true", help="list every known answer that was not flagged")
    args = ap.parse_args()

    _, _, spec = flag_all.load_pipeline()
    requests = flag_all.requests_to_read(spec)
    flagged = {acc: row.flagged for acc, row in reads.screened().items()}

    labels: dict[tuple[str, str], tuple[str, str]] = {}
    ids = {r["id"] for r in requests}
    for line in (flag_all.GOLD / "judgments.jsonl").open():
        j = json.loads(line)
        if j["query"] in ids and j["acc"] in flagged:
            labels[(j["query"], j["acc"])] = (j["label"], j["source"])

    hit, total = collections.Counter(), collections.Counter()
    misses = []
    for (query, acc), (label, source) in labels.items():
        if label not in ("relevant", "partially_relevant"):
            continue
        total[label] += 1
        if query in flagged[acc]:
            hit[label] += 1
        else:
            misses.append((query, acc, label, source))

    n_flags = sum(len(v) for v in flagged.values())
    known_no = sum(1 for (q, a), (label, _) in labels.items() if label == "not_relevant" and q in flagged[a])
    unread = sum(1 for a, qs in flagged.items() for q in qs if (q, a) not in labels)
    print(f"datasets read: {len(flagged)}, flags: {n_flags} "
          f"({n_flags / max(1, len(flagged)):.1f} per dataset of {len(requests)} requests)")
    for label in ("relevant", "partially_relevant"):
        if total[label]:
            print(f"known {label}: flagged {hit[label]} of {total[label]} ({100 * hit[label] / total[label]:.0f}%)")
    print(f"flags on pairs judged not_relevant: {known_no}; flags on pairs never read: {unread}")
    by_request = collections.Counter(query for query, *_ in misses)
    print("misses per request:", dict(by_request.most_common()))
    if args.misses:
        for row in sorted(misses):
            print(*row)


if __name__ == "__main__":
    main()
