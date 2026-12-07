#!/usr/bin/env python3
"""Write judged synonym types into value_mappings.yaml (SYNONYM_TYPES.md).

    python backend/vocabulary/tools/apply_synonym_types.py DECISIONS.jsonl [...]

Each decision line: {"column", "key", "types": {"<n>": 0..6}, "remove": {"<n>": reason},
"notes": {...}}, where <n> numbers the concept's synonyms in file order. The file is
edited line by line, so everything else stays as it is: a synonym's `weight:` line
becomes `type:`, a plain-string synonym becomes `term:` + `type:`, a removed synonym
is deleted and listed in removed_synonyms.yaml. Concepts without a decision keep
their lines. Afterwards the file is parsed again and every concept's synonyms are
checked against the old ones and the decisions.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

HERE = Path(__file__).resolve().parents[1]
VOCAB = HERE / "lists" / "value_mappings.yaml"
REMOVED = HERE / "lists" / "removed_synonyms.yaml"

COLUMN_RE = re.compile(r"^([a-z_]+):\s*$")
CONCEPT_RE = re.compile(r"^  ([^\s#][^:]*):\s*$")
SYNONYMS_RE = re.compile(r"^    synonyms:\s*$")
ITEM_RE = re.compile(r"^    - (.*)$")
FIELD_RE = re.compile(r"^      (\S.*)$")


def load_decisions(paths: List[Path]) -> Dict[Tuple[str, str], dict]:
    decisions: Dict[Tuple[str, str], dict] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                key = (d["column"], d["key"])
                if key in decisions:
                    raise SystemExit(f"{key} decided twice")
                decisions[key] = d
    return decisions


def item_term(first: str, rest: List[str]) -> str:
    """The synonym's text, from its item lines (a plain scalar or term: ...)."""
    text = "\n".join(["- " + first] + ["  " + r[6:] if r.startswith("      ") else r for r in rest])
    value = yaml.safe_load(text)[0]
    return str(value["term"] if isinstance(value, dict) else value)


def rewrite(lines: List[str], decisions: Dict[Tuple[str, str], dict]) -> Tuple[List[str], list]:
    out: List[str] = []
    removed: list = []
    column = concept = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if m := COLUMN_RE.match(line):
            column, concept = m.group(1), None
        elif m := CONCEPT_RE.match(line):
            concept = m.group(1).strip().strip("'\"")
        if not (SYNONYMS_RE.match(line) and (column, concept) in decisions):
            out.append(line)
            i += 1
            continue
        out.append(line)
        i += 1
        d = decisions[(column, concept)]
        n = 0
        while i < len(lines) and (m := ITEM_RE.match(lines[i])):
            first = m.group(1)
            j = i + 1
            rest = []
            while j < len(lines) and lines[j].startswith("      "):
                rest.append(lines[j])
                j += 1
            term = item_term(first, rest)
            key = str(n)
            if key in d.get("remove", {}):
                removed.append({"column": column, "concept": concept, "term": term,
                                "reason": d["remove"][key]})
            elif key in d.get("types", {}):
                kind = int(d["types"][key])
                if first.startswith("term:"):
                    kept = [r for r in rest if not FIELD_RE.match(r) or not
                            re.match(r"(weight|type):", FIELD_RE.match(r).group(1))]
                    out += ["    - " + first] + kept + [f"      type: {kind}"]
                else:
                    out += ["    - term: " + first] + rest + [f"      type: {kind}"]
            else:
                raise SystemExit(f"{column}.{concept} synonym {n} ({term!r}) has no decision")
            n += 1
            i = j
        undecided = set(d.get("types", {})) | set(d.get("remove", {}))
        if any(int(k) >= n for k in undecided):
            raise SystemExit(f"{column}.{concept}: decisions for {n}+ synonyms, file has {n}")
    return out, removed


def check(old: dict, new: dict, decisions: Dict[Tuple[str, str], dict]) -> None:
    def terms(entry: dict) -> List[str]:
        return [str(s["term"] if isinstance(s, dict) else s) for s in entry.get("synonyms") or []]
    for column, entries in old.items():
        for concept, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            after = new[column][concept]
            assert {k: v for k, v in entry.items() if k != "synonyms"} == \
                   {k: v for k, v in after.items() if k != "synonyms"}, (column, concept)
            d = decisions.get((column, concept))
            if d is None:
                assert entry.get("synonyms") == after.get("synonyms"), (column, concept)
                continue
            kept = [(t, int(d["types"][str(n)])) for n, t in enumerate(terms(entry))
                    if str(n) not in d.get("remove", {})]
            got = [(str(s["term"]), int(s["type"])) for s in after.get("synonyms") or []]
            assert got == kept, (column, concept)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("decisions", type=Path, nargs="+")
    ap.add_argument("--dry-run", action="store_true", help="check only, write nothing")
    ap.add_argument("--vocab", type=Path, default=VOCAB,
                    help="the vocabulary file (also cognitive_atlas_constructs.yaml)")
    args = ap.parse_args()
    decisions = load_decisions(args.decisions)
    text = args.vocab.read_text()
    old = yaml.safe_load(text)
    lines, removed = rewrite(text.splitlines(), decisions)
    new_text = "\n".join(lines) + "\n"
    check(old, yaml.safe_load(new_text), decisions)
    if args.dry_run:
        print(f"dry run: {len(decisions)} concepts, {len(removed)} removals; checks passed")
        return
    args.vocab.write_text(new_text)
    previous = yaml.safe_load(REMOVED.read_text()) if REMOVED.exists() else None
    entries = (previous or {}).get("removed", []) + removed
    REMOVED.write_text(
        "# Synonyms taken out of value_mappings.yaml because they do not name the concept\n"
        "# (backend/vocabulary/SYNONYM_TYPES.md). Each with the judge's reason.\n"
        + yaml.safe_dump({"removed": entries}, sort_keys=False, allow_unicode=True, width=100))
    print(f"{len(decisions)} concepts typed, {len(removed)} synonyms removed")


if __name__ == "__main__":
    main()
