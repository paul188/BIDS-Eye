"""Build the field term table from Cognitive Atlas and the papers.

One row per concept key; each term carries where it comes from:
  ca_task      a Cognitive Atlas task that measures the concept ("oddball task" -> "oddball")
  ca_narrower  a Cognitive Atlas concept that is a kind or part of it
  ca_alias     an alias of the concept or task
  paper_list   named in a list after the key in the papers ("ERP components such as the P300")
  paper_cooc   occurs in the same 3-sentence window far more often than chance

Keys and terms are normalized like the paper parses: noun lemma, other words as
written ("oddball paradigms" -> "oddball paradigm"). A key with a generic head
("task", "paradigm", ...) is also stored without it.

Every term is counted in the catalogue (production, read-only, search_tsv as the
search does). Terms no dataset uses are dropped; terms more than 90 datasets use
are kept but marked too_common (the limit the search applies to the model's
alternatives, backend/llm/preprocess/topics.py).

Usage:
  PYTHONPATH=~/.cache/bidseye_grammar/nlplib python3 build_table.py CA_DIR PAPERS_JSON OUT_JSON
CA_DIR holds task/*.json and concept/*.json (Cognitive Atlas API v-alpha details).
"""
from __future__ import annotations

import glob
import json
import os
import re
import shlex
import subprocess
import sys
from collections import defaultdict
from functools import lru_cache

import spacy

from papers_extract import GENERIC_HEADS, NOUNISH

TOO_COMMON = 90
MIN_LIST_PAPERS = 1   # score_table.py compares 1 and 2
NLP = spacy.load("en_core_web_sm", disable=["ner", "parser"])
_SPLIT = re.compile(r"[^a-z0-9]+")


@lru_cache(maxsize=None)
def norm_text(text: str) -> str:
    """Normalize a name like the paper keys."""
    doc = NLP(text.lower())
    words = []
    for tok in doc:
        if tok.is_punct or tok.is_space:
            continue
        words.append(tok.lemma_.lower() if tok.pos_ in NOUNISH else tok.text.lower())
    return " ".join(words)


def strip_generic(key: str) -> str | None:
    words = key.split()
    if len(words) > 1 and words[-1] in GENERIC_HEADS:
        return " ".join(words[:-1])
    return None


def tsquery(surface: str) -> str | None:
    words = [w for w in _SPLIT.split(surface.lower()) if w]
    return " <-> ".join(words) if words else None


def psql(sql: str) -> str:
    """Run *sql* read-only against the catalogue and return its rows, tab-separated.

    The command comes from BIDSEYE_PSQL: any shell command that reads SQL on
    stdin and prints unaligned, tab-separated rows, for example
    psql -At -F"<TAB>" -v ON_ERROR_STOP=1 -f - (with the connection options of
    your database). Keep the server's own command in your private notes."""
    command = os.environ.get("BIDSEYE_PSQL")
    if not command:
        sys.exit("Set BIDSEYE_PSQL to a command that runs SQL from stdin read-only "
                 "and prints tab-separated rows (see psql() in build_table.py).")
    return subprocess.run(shlex.split(command), input=sql, capture_output=True,
                          text=True, check=True).stdout


def count_in_catalogue(surfaces: list[str]) -> dict[str, int]:
    """Datasets whose search_tsv matches each term (production, read-only)."""
    queries = {s: tsquery(s) for s in surfaces}
    queries = {s: q for s, q in queries.items() if q}
    values = ",".join("('" + s.replace("'", "''") + "','" + q.replace("'", "''") + "')"
                      for s, q in queries.items())
    sql = (f"SELECT v.s, (SELECT count(*) FROM bids_datasets d WHERE d.search_tsv @@ to_tsquery('english', v.q)) "
           f"FROM (VALUES {values}) v(s, q);\n")
    out = psql(sql)
    counts = {}
    for line in out.splitlines():
        s, n = line.rsplit("\t", 1)
        counts[s] = int(n)
    return counts


def load_ca(ca_dir: str):
    concepts = {}
    for path in glob.glob(f"{ca_dir}/concept/*.json"):
        c = json.load(open(path))
        concepts[c["id"]] = c
    tasks = [json.load(open(p)) for p in glob.glob(f"{ca_dir}/task/*.json")]
    return concepts, tasks


def aliases(item) -> list[str]:
    return [a.strip() for a in re.split(r"[;,]", item.get("alias") or "") if a.strip()]


def main(ca_dir: str, papers_json: str, out_json: str) -> None:
    rows = defaultdict(dict)       # key -> term surface -> {"sources": set, "support": int}

    def add(key: str, term: str, source: str, support: int = 1) -> None:
        if not key or not term:
            return
        for k in {key, strip_generic(key)} - {None}:
            # A term that contains the key ("ERP amplitude" for "ERP") finds nothing the key misses.
            if f" {k} " in f" {norm_text(term)} ":
                continue
            entry = rows[k].setdefault(term, {"sources": set(), "support": 0})
            entry["sources"].add(source)
            entry["support"] = max(entry["support"], support)

    concepts, tasks = load_ca(ca_dir)
    print("Cognitive Atlas:", len(concepts), "concepts,", len(tasks), "tasks", file=sys.stderr)
    for c in concepts.values():
        key = norm_text(c["name"])
        for a in aliases(c):
            add(key, a.lower(), "ca_alias")
        for rel in c.get("relationships") or []:
            if rel.get("direction") == "parent" and rel.get("name"):
                add(norm_text(rel["name"]), c["name"].lower(), "ca_narrower")
    for t in tasks:
        name = t["name"].lower()
        short = strip_generic(norm_text(name))
        terms = [name] + ([short] if short else []) + [a.lower() for a in aliases(t)]
        for c in t.get("concepts") or []:
            ckey = norm_text(c["name"])
            for term in terms:
                add(ckey, term, "ca_task")
        tkey = norm_text(name)
        for a in aliases(t):
            add(tkey, a.lower(), "ca_alias")

    papers = json.load(open(papers_json))
    surface = {k: v["surface"] for k, v in papers["vocab"].items()}
    surface.update(papers.get("surface_extra", {}))
    for broader, narrower in papers["hearst"].items():
        for nkey, n in narrower.items():
            if n >= MIN_LIST_PAPERS:
                add(broader, surface.get(nkey, nkey), "paper_list", n)
    for key, related in papers["cooc"].items():
        for nkey, pmi, n in related:
            add(key, surface.get(nkey, nkey), "paper_cooc", n)

    terms = sorted({t for r in rows.values() for t in r})
    print("rows", len(rows), "distinct terms", len(terms), file=sys.stderr)
    counts = {}
    for i in range(0, len(terms), 2000):
        counts.update(count_in_catalogue(terms[i:i + 2000]))
    keys = sorted(rows)
    key_counts = {}
    for i in range(0, len(keys), 2000):
        key_counts.update(count_in_catalogue(keys[i:i + 2000]))

    table = {}
    for key, entries in rows.items():
        kept = []
        for term, e in entries.items():
            n = counts.get(term, 0)
            if n == 0:
                continue
            kept.append({"term": term, "sources": sorted(e["sources"]), "support": e["support"],
                         "datasets": n, "too_common": n > TOO_COMMON})
        if kept:
            kept.sort(key=lambda x: (-len(x["sources"]), -x["support"], x["term"]))
            table[key] = {"datasets": key_counts.get(key, 0), "terms": kept}
    meta = {"too_common": TOO_COMMON, "min_list_papers": MIN_LIST_PAPERS,
            "sources": {"cognitive_atlas": "https://www.cognitiveatlas.org/api/v-alpha (CC BY-SA 3.0)",
                        "papers": "1,728 Europe PMC open-access full texts (benchmarks/demand/work/epmc_xml)"}}
    json.dump({"meta": meta, "rows": table}, open(out_json, "w"), indent=0)
    n_terms = sum(len(r["terms"]) for r in table.values())
    print("table rows", len(table), "terms", n_terms, file=sys.stderr)


if __name__ == "__main__":
    main(*sys.argv[1:4])
