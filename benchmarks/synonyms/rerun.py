"""Rerun the gold searches with the table's terms added, all other conditions kept.

For each text-judged gold request, the SQL of run livemergea (4f49468) is run
on production (read-only) twice or more:
  baseline   as stored (only the subject count join replaced by d.n_subjects)
  <variant>  every non-negated "d.search_tsv @@ to_tsquery('english', 'X')"
             becomes "(... 'X' ... OR d.search_tsv @@ to_tsquery('english', 'T1 | T2 ...'))",
             with the table terms for the words of X (score_table.phrase_keys).
Then recall and precision of baseline and variants against the gold answers.

With --question the table is also looked up for the concepts of the question
(question_keys), and their terms are added to every text search of the request:
the model may have searched other words than the concept the user named.

New hits that are not relevant or partially relevant are split into those a
gold judge read and those nobody read (counted as not relevant by the gold set).

Usage: PYTHONPATH=~/.cache/bidseye_grammar/nlplib python3 rerun.py TABLE_JSON OUT_JSON [--question] [--variants a,b]
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter

from build_table import NLP, NOUNISH, norm_text
from score_table import (D, KEY_MAX, KEY_MAX_ONE_WORD, TERMS_PER_KEY, VARIANTS, psql,
                         searched_phrases, usable)

RERUN_VARIANTS = ["atlas+lists>=2", "paper_lists>=1", "all"]
# Heads that name the request, not its subject: "fMRI dataset", "healthy participants".
BOILERPLATE = {"dataset", "datum", "data", "database", "study", "experiment", "subject", "participant", "people",
               "person", "patient", "type", "size", "number", "sample", "paper", "version", "file"}


def question_keys(question: str, rows: dict) -> list[str]:
    toks = [t for t in NLP(question.lower()) if not (t.is_punct or t.is_space)]
    words = [t.lemma_.lower() if t.pos_ in NOUNISH else t.text.lower() for t in toks]
    found, covered = [], set()
    for size in (3, 2, 1):
        for i in range(len(words) - size + 1):
            span = set(range(i, i + size))
            key = " ".join(words[i:i + size])
            limit = KEY_MAX if size > 1 else KEY_MAX_ONE_WORD
            if (span & covered or key not in rows or rows[key]["datasets"] > limit
                    or words[i + size - 1] in BOILERPLATE):
                continue
            found.append(key)
            covered |= span
    return found


def key_terms(keys: list, rows: dict, sources: set, min_list: int) -> list:
    terms = []
    for key in keys:
        terms += [t["term"] for t in rows[key]["terms"] if usable(t, sources, min_list)][:TERMS_PER_KEY]
    return terms
ATOM_RE = re.compile(r"(?<!NOT )(\b\w+)\.search_tsv\s*@@\s*TO_TSQUERY\('english',\s*'([^']*)'\)", re.I)


def plain_sql(sql: str) -> str:
    sql = sql.rstrip().rstrip(";")
    sql = re.sub(r"LEFT JOIN bids_objects AS o ON o\.dataset_id = d\.id AND NOT o\.subject IS NULL", "", sql)
    return sql.replace("COUNT(DISTINCT o.subject)", "MAX(d.n_subjects)")


TOKEN = re.compile(r"[a-z][a-z0-9\-]*")
QUESTION_KEY_MAX = 100


def term_query(term: str, label: str) -> str | None:
    words = [w for w in re.split(r"[^a-z0-9]+", term.lower()) if w]
    if not words:
        return None
    return " <-> ".join(f"{w}{label}" for w in words) if len(words) > 1 else f"{words[0]}{label}"


def widen_atom(atom: str, rows: dict, sources: set, min_list: int) -> tuple[str, set]:
    """The atom with each key's words ORed with the key's terms, word by word.

    "graph & phenotype & disease" -> "graph & phenotype & (disease | depression | ...)".
    Returns the new atom and the keys used.
    """
    tokens = [(m.start(), m.end(), m.group(0)) for m in TOKEN.finditer(atom)
              if not atom[max(0, m.start() - 1):m.start()] == "<"]
    norms = [norm_text(t[2]) for t in tokens]
    edits, used = [], set()
    i = 0
    while i < len(tokens):
        done = False
        for size in (3, 2, 1):
            if i + size > len(tokens):
                continue
            key = " ".join(norms[i:i + size])
            if key not in rows:
                continue
            terms = [t["term"] for t in rows[key]["terms"] if usable(t, sources, min_list)][:TERMS_PER_KEY]
            if not terms:
                continue
            start, end = tokens[i][0], tokens[i + size - 1][1]
            # Part of a longer phrase ("rest <-> task <-> rest"): left as it is.
            before, after = atom[:start].rstrip(), re.sub(r"^:A?B?", "", atom[end:]).lstrip()
            if before.endswith(">") or after.startswith("<"):
                continue
            if atom[end:end + 3] == ":AB" or atom[end:end + 2] == ":A":
                label = ":AB" if atom[end:end + 3] == ":AB" else ":A"
                end += len(label)
            else:
                label = ""
            parts = [atom[start:end]] + [q for q in (term_query(t, label) for t in terms) if q]
            edits.append((start, end, "(" + " | ".join(f"({p})" if " " in p else p for p in parts) + ")"))
            used.add(key)
            i += size
            done = True
            break
        if not done:
            i += 1
    for start, end, text in reversed(edits):
        atom = atom[:start] + text + atom[end:]
    return atom, used


def widened(sql: str, rows: dict, sources: set, min_list: int, extra_terms: list = ()) -> tuple[str, int]:
    """Every non-negated search_tsv atom widened word by word; extra_terms (concepts of the
    question the model did not search) ORed to the atom as further alternatives."""
    count = 0
    extra = " | ".join(f"({q})" if " " in q else q for q in
                       sorted({term_query(t, "") for t in extra_terms} - {None})).replace("'", "''")

    def replace(m: re.Match) -> str:
        nonlocal count
        alias, atom = m.group(1), m.group(2)
        new_atom, used = widen_atom(atom.replace("''", "'"), rows, sources, min_list)
        new_atom = new_atom.replace("'", "''")
        if not used and not extra:
            return m.group(0)
        count += 1
        text = f"{alias}.search_tsv @@ to_tsquery('english', '{new_atom}')"
        if extra:
            text = f"({text} OR {alias}.search_tsv @@ to_tsquery('english', '{extra}'))"
        return text

    new = ATOM_RE.sub(replace, sql)
    return new, count


def main(table_json: str, out_json: str, use_question: bool = False, variants: list | None = None) -> None:
    variants = variants or RERUN_VARIANTS
    rows = json.load(open(table_json))["rows"]
    read_by_judge: dict = {}
    for line in open(D + "gold/judgments.jsonl"):
        j = json.loads(line)
        if j.get("source") in ("judged", "reviewed"):
            read_by_judge.setdefault(j["query"], set()).add(j["acc"])
    truth = json.load(open(D + "gold/requests_truth.json"))["queries"]
    run = {r["id"]: r for r in json.load(open(D + "results/2026-11-17_livemergea_4f49468.json"))["results"]}
    judged = [q for q, v in truth.items() if v.get("scored", True) and v["method"] == "judged" and v["relevant"]
              and searched_phrases(run[q].get("sql") or "")]
    statements = ["SET statement_timeout = '120s';"]
    widened_atoms = {}
    for q in judged:
        base = plain_sql(run[q]["sql"])
        statements.append(f"SELECT '{q}', 'baseline', accession_id FROM ({base}) x;")
        qkeys = []
        if use_question:
            searched_words = {norm_text(w) for ph in searched_phrases(run[q]["sql"]) for w in ph.split()}
            qkeys = [k for k in question_keys(run[q]["question"], rows)
                     if rows[k]["datasets"] <= QUESTION_KEY_MAX and not set(k.split()) & searched_words]
        for variant in variants:
            sources, min_list = VARIANTS[variant]
            sql, n = widened(base, rows, sources, min_list, key_terms(qkeys, rows, sources, min_list))
            widened_atoms[(q, variant)] = n
            if n:
                statements.append(f"SELECT '{q}', '{variant}', accession_id FROM ({sql}) x;")
    out = psql("\n".join(statements) + "\n")
    got: dict = {}
    for line in out.splitlines():
        if line.count("\t") != 2:
            continue
        q, variant, acc = line.split("\t")
        got.setdefault((q, variant), set()).add(acc)

    report = {}
    for variant in ["baseline"] + variants:
        T = Counter()
        per = []
        for q in judged:
            v = truth[q]
            rel, part = set(v["relevant"]), set(v["partially_relevant"])
            base = got.get((q, "baseline"), set())
            res = got.get((q, variant), base) if variant != "baseline" else base
            T["rel"] += len(rel)
            T["found"] += len(rel & res)
            T["returned"] += len(res)
            T["good"] += len((rel | part) & res)
            other = res - base - rel - part
            unread = other - read_by_judge.get(q, set())
            T["new_rel"] += len(rel & res - base)
            T["new_part"] += len(part & res - base)
            T["new_wrong_read"] += len(other - unread)
            T["new_unread"] += len(unread)
            per.append({"request": q, "returned": len(res), "relevant_found": len(rel & res), "relevant": len(rel),
                        "new_relevant": len(rel & res - base), "new_partial": len(part & res - base),
                        "new_other": len(other), "new_unread": len(unread)})
        report[variant] = {"recall": T["found"] / T["rel"], "precision": T["good"] / max(T["returned"], 1),
                           "returned": T["returned"], "requests": per}
        print(f"{variant:16} recall {T['found']:4}/{T['rel']} = {T['found']/T['rel']:.1%}   "
              f"precision {T['good']/max(T['returned'],1):.1%}  new: relevant {T['new_rel']}, partial {T['new_part']}, "
              f"read and wrong {T['new_wrong_read']}, never read {T['new_unread']}")
    json.dump({"report": report, "ids": {f"{q}|{v}": sorted(a) for (q, v), a in got.items()}, "widened_atoms": {f"{q}|{v}": n for (q, v), n in widened_atoms.items()}},
              open(out_json, "w"), indent=1)


if __name__ == "__main__":
    flags = [a for a in sys.argv[3:]]
    chosen = next((f.split("=", 1)[1].split(",") for f in flags if f.startswith("--variants=")), None)
    main(sys.argv[1], sys.argv[2], "--question" in flags, chosen)
