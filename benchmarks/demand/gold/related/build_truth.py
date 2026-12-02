#!/usr/bin/env python3
"""Expected answers of the related-diseases gold requests (requests.yaml) → truth.json.

A dataset is relevant when it records a diagnosis of the request's `codes`,
partially relevant for `partial_codes`, not relevant when it records only
`not_codes`; every other dataset is left unread and counts neither way.
truth.json has the format of ../requests_truth.json, so eval_recall.py
scores a run against it:

    python3 build_truth.py      # in this folder
    python3 benchmarks/recall/eval_recall.py score <run.json> \\
        --truth benchmarks/demand/gold/related/truth.json --held-out-file <empty file>
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def build(requests: list, facts: list) -> dict:
    queries = {}
    for request in requests:
        codes = set(request["codes"])
        partial_codes = set(request.get("partial_codes") or [])
        not_codes = set(request.get("not_codes") or [])
        relevant, partial, not_relevant = [], [], []
        for row in facts:
            recorded = set(row["diagnoses"])
            if recorded & codes:
                relevant.append(row["acc"])
            elif recorded & partial_codes:
                partial.append(row["acc"])
            elif recorded & not_codes:
                not_relevant.append(row["acc"])
        queries[request["id"]] = {
            "method": "judged", "source": "written_request", "type": "recorded_codes",
            "scored": True, "question": request["question"],
            "relevant": relevant, "partially_relevant": partial,
            "not_relevant": not_relevant, "unsure": [],
        }
    return queries


def main() -> None:
    requests = yaml.safe_load((HERE / "requests.yaml").read_text(encoding="utf-8"))["queries"]
    facts = [json.loads(line) for line in (HERE / "facts.jsonl").read_text().splitlines() if line]
    truth = {
        "snapshot_date": "2026-12-02",
        "judged_by": "Rules on recorded diagnoses (requests.yaml codes, chosen by hand)",
        "note": "Datasets with no code of a request's lists are unread for it and count "
                "neither way: a dataset that only says the disease in its text is not judged.",
        "catalogue": [row["acc"] for row in facts],
        "queries": build(requests, facts),
    }
    (HERE / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    for qid, t in truth["queries"].items():
        print(f"{qid:36} relevant {len(t['relevant']):3}  partial {len(t['partially_relevant']):3}"
              f"  not {len(t['not_relevant']):3}")


if __name__ == "__main__":
    main()
