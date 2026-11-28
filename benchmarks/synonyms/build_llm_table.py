"""Term table from the language model's answers (llm_terms.py), checked against the catalogue.

Each answered term is counted in the catalogue (production, read-only) and
looked up in the paper vocabulary (papers.json, phrases from at least 5 papers):
  datasets    terms no dataset uses are dropped; more than 90: too_common
  support     papers that use the term (0 when fewer than 5), the evidence
              that the field writes it this way
Same format as build_table.py, source "llm".

Usage: PYTHONPATH=~/.cache/bidseye_grammar/nlplib python3 build_llm_table.py CACHE_DIR OUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from build_table import TOO_COMMON, count_in_catalogue, norm_text, tsquery
from llm_terms import parsed


def main(cache: str, out_json: str) -> None:
    cache = Path(cache)
    keys = json.load(open(cache / "keys.json"))
    by_surface: dict = {}
    for key, v in keys.items():
        by_surface.setdefault(v["surface"].strip("() "), []).append(key)
    vocab = json.load(open(cache / "papers.json"))["vocab"]

    answers: dict = {}
    for line in open(cache / "llm_terms.jsonl"):
        row = json.loads(line)
        value = parsed(row["answer"])
        if value is None:
            continue
        asked = set(row["terms"])
        for item in value["terms"]:
            term = (item.get("term") or "").strip()
            if term in asked:
                answers[term] = [a.strip().lower() for a in item.get("alternatives") or [] if a.strip()]
    rows: dict = {}
    for surface, alternatives in answers.items():
        for key in by_surface.get(surface, []):
            for alt in alternatives:
                if not tsquery(alt) or f" {key} " in f" {norm_text(alt)} ":
                    continue
                rows.setdefault(key, {})[alt] = vocab.get(norm_text(alt), {}).get("papers", 0)
    terms = sorted({t for r in rows.values() for t in r})
    print(f"answered keys {len(answers)}, rows {len(rows)}, distinct terms {len(terms)}", file=sys.stderr)
    counts: dict = {}
    for i in range(0, len(terms), 2000):
        counts.update(count_in_catalogue(terms[i:i + 2000]))
    table = {}
    for key, entries in rows.items():
        kept = [{"term": t, "sources": ["llm"], "support": papers, "datasets": counts.get(t, 0),
                 "too_common": counts.get(t, 0) > TOO_COMMON}
                for t, papers in entries.items() if counts.get(t, 0) > 0]
        if kept:
            kept.sort(key=lambda x: (-x["support"], x["term"]))
            table[key] = {"datasets": keys[key]["datasets"], "terms": kept}
    meta = {"too_common": TOO_COMMON, "source": "gemini-2.5-flash, temperature 0, llm_terms.py; key words only"}
    json.dump({"meta": meta, "rows": table}, open(out_json, "w"), indent=0)
    print(f"table rows {len(table)}, terms {sum(len(r['terms']) for r in table.values())}", file=sys.stderr)


if __name__ == "__main__":
    main(*sys.argv[1:3])
