#!/usr/bin/env python3
"""Change the type of single synonyms in value_mappings.yaml (SYNONYM_TYPES.md).

    python backend/vocabulary/tools/retype_synonyms.py CHANGES.jsonl [...] --expect 6 [--dry-run]

Each line: {"column": "task", "key": "<concept>", "types": {"<n>": 0..6}, "notes": {...}},
where <n> numbers the concept's synonyms in file order ("column" defaults to task). A
synonym whose current type is not --expect is refused, so a decision made on an older
file cannot overwrite a newer one. Only the `type:` lines change; the file is parsed
again afterwards and every other synonym checked unchanged. Each change is listed in
synonym_type_decisions/retyped.jsonl with its note.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

HERE = Path(__file__).resolve().parents[1]
VOCAB = HERE / "lists" / "value_mappings.yaml"
LOG = HERE / "synonym_type_decisions" / "retyped.jsonl"

COLUMN_RE = re.compile(r"^([a-z_]+):\s*$")
CONCEPT_RE = re.compile(r"^  ([^\s#][^:]*):\s*$")
SYNONYMS_RE = re.compile(r"^    synonyms:\s*$")
ITEM_RE = re.compile(r"^    - ")
TYPE_RE = re.compile(r"^      type: (\d)\s*$")


def load(paths: List[Path]) -> Dict[Tuple[str, str], dict]:
    changes: Dict[Tuple[str, str], dict] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                key = (d.get("column", "task"), d["key"])
                if key in changes:
                    raise SystemExit(f"{key} given twice")
                changes[key] = d
    return changes


def rewrite(lines: List[str], changes: Dict[Tuple[str, str], dict], expect: int) -> Tuple[List[str], list]:
    out, done = list(lines), []
    column: Optional[str] = None
    concept: Optional[str] = None
    n = -1
    in_synonyms = False
    for i, line in enumerate(lines):
        if m := COLUMN_RE.match(line):
            column, concept, in_synonyms = m.group(1), None, False
        elif m := CONCEPT_RE.match(line):
            concept, in_synonyms = m.group(1).strip().strip("'\""), False
        elif SYNONYMS_RE.match(line):
            in_synonyms, n = True, -1
        elif in_synonyms and ITEM_RE.match(line):
            n += 1
        elif in_synonyms and not line.startswith("      "):
            in_synonyms = False
        if not in_synonyms or (column, concept) not in changes:
            continue
        m = TYPE_RE.match(line)
        new = changes[(column, concept)]["types"].get(str(n)) if m else None
        if m and new is not None:
            if int(m.group(1)) != expect:
                raise SystemExit(f"{column}.{concept} synonym {n}: type {m.group(1)}, expected {expect}")
            out[i] = f"      type: {int(new)}"
            done.append((column, concept, n, int(m.group(1)), int(new)))
    return out, done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("changes", type=Path, nargs="+")
    ap.add_argument("--expect", type=int, required=True, help="the type every changed synonym has now")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    changes = load(args.changes)
    text = VOCAB.read_text()
    old = yaml.safe_load(text)
    lines, done = rewrite(text.splitlines(), changes, args.expect)
    wanted = sum(len(d["types"]) for d in changes.values())
    if len(done) != wanted:
        raise SystemExit(f"{wanted} decisions, {len(done)} synonyms found: a key or number does not exist")
    new = yaml.safe_load("\n".join(lines) + "\n")
    changed = {(c, k, n): t for c, k, n, _, t in done}
    for column, entries in old.items():
        if not isinstance(entries, dict):
            continue
        for key, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            for n, (a, b) in enumerate(zip(entry.get("synonyms") or [], new[column][key].get("synonyms") or [])):
                want = dict(a) if isinstance(a, dict) else a
                if (column, key, n) in changed:
                    want["type"] = changed[(column, key, n)]
                assert b == want, (column, key, n)
    real = [d for d in done if d[3] != d[4]]
    print(f"{len(done)} synonyms decided, {len(real)} changed")
    if args.dry_run:
        return
    VOCAB.write_text("\n".join(lines) + "\n")
    with LOG.open("a") as log:
        for column, key, n, before, after in real:
            syn = old[column][key]["synonyms"][n]
            note = changes[(column, key)].get("notes", {}).get(str(n), "")
            log.write(json.dumps({"column": column, "concept": key, "term": syn["term"], "from": before,
                                  "to": after, "note": note}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
