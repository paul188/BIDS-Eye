"""The concept keys the term table covers, chosen without looking at the gold misses.

  cognitive_atlas  every concept and task name (and task alias) of the Cognitive Atlas
  catalogue        the 1,530 multi-word candidates of benchmarks/phrases/phrase_candidates.json
  papers           noun phrases from at least MIN_PAPERS of the 1,728 papers that
                   3..400 datasets use (one word: 3..200); fewer are rare, more are generic

Every key is counted in the catalogue (production, read-only).

Usage: PYTHONPATH=~/.cache/bidseye_grammar/nlplib python3 keys.py CACHE_DIR
Writes CACHE_DIR/keys.json: key -> {"sources": [...], "datasets": n, "papers": n}.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from build_table import count_in_catalogue, norm_text

MIN_PAPERS = 20
REPO = Path(__file__).resolve().parents[2]
GOOD = re.compile(r"^[a-z][a-z0-9\- ']*[a-z0-9]$")


def main(cache: str) -> None:
    cache = Path(cache)
    keys: dict = {}

    def add(name: str, source: str) -> None:
        key = norm_text(name.strip().lower())
        if not key or not GOOD.match(key) or len(key) < 3:
            return
        keys.setdefault(key, {"sources": set(), "surface": name.strip().lower()})["sources"].add(source)

    for kind in ("concept", "task"):
        for item in json.load(open(cache / "ca" / f"{kind}.json")):
            add(item["name"], "cognitive_atlas")
            for alias in re.split(r"[;,]", item.get("alias") or ""):
                if len(alias.strip()) > 2:
                    add(alias, "cognitive_atlas")
    for c in json.load(open(REPO / "benchmarks/phrases/phrase_candidates.json"))["candidates"]:
        add(c["phrase"], "catalogue")
    vocab = json.load(open(cache / "papers.json"))["vocab"]
    for key, v in vocab.items():
        if v["papers"] >= MIN_PAPERS:
            add(v["surface"], "papers")

    names = sorted(keys)
    counts = {}
    for i in range(0, len(names), 2000):
        counts.update(count_in_catalogue([keys[k]["surface"] for k in names[i:i + 2000]]))
    out = {}
    for key in names:
        info = keys[key]
        n = counts.get(info["surface"], 0)
        if info["sources"] == {"papers"}:
            limit = 200 if " " not in key else 400
            if not 3 <= n <= limit:
                continue
        out[key] = {"surface": info["surface"], "sources": sorted(info["sources"]), "datasets": n,
                    "papers": vocab.get(key, {}).get("papers", 0)}
    json.dump(out, open(cache / "keys.json", "w"), indent=0)
    by = {}
    for v in out.values():
        for s in v["sources"]:
            by[s] = by.get(s, 0) + 1
    print("keys", len(out), by, file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
