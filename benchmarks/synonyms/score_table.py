"""Score the term table on the gold requests, with automatic lookup.

For each text-judged gold request: the table keys found in the question (longest
match first; keys more than KEY_MAX datasets use are skipped as too general),
their terms ORed into one search, restricted to the data type the question names.
Compared with run livemergea (4f49468), as score.py does for the hand-written sets.

Usage: PYTHONPATH=~/.cache/bidseye_grammar/nlplib python3 score_table.py TABLE_JSON [OUT_JSON]
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter

from build_table import NLP, NOUNISH, tsquery

D = "benchmarks/demand/"
HERE = "benchmarks/synonyms/"
KEY_MAX = 400
KEY_MAX_ONE_WORD = 200
TERMS_PER_KEY = 15
CA = {"ca_task", "ca_narrower", "ca_alias"}
# variant -> (sources, least papers for a paper_list term)
VARIANTS = {
    "cognitive_atlas": (CA, 1),
    "paper_lists>=2": ({"paper_list"}, 2),
    "paper_lists>=1": ({"paper_list"}, 1),
    "paper_cooc": ({"paper_cooc"}, 1),
    "atlas+lists>=2": (CA | {"paper_list"}, 2),
    "all": (CA | {"paper_list", "paper_cooc"}, 1),
    # build_llm_table.py: support = papers that use the term (0 below 5)
    "llm": ({"llm"}, 0),
    "llm_in_papers": ({"llm"}, 5),
}


def usable(term: dict, sources: set, min_list: int) -> bool:
    if term["too_common"]:
        return False
    srcs = set(term["sources"]) & sources
    if srcs <= {"paper_list", "llm"} and term["support"] < min_list:
        return False
    return bool(srcs)
MODALITY = {"fmri": "functional_mri", "eeg": "electroencephalography", "dti": "diffusion_mri",
            "diffusion": "diffusion_mri", "meg": "magnetoencephalography"}


ATOM = re.compile(r"\w+\.search_tsv\s*@@\s*TO_TSQUERY\('english',\s*'([^']*)'\)", re.I)


def searched_phrases(sql: str) -> list[str]:
    """The phrases the run searched in dataset texts: "isolated & words" -> "isolated words".

    In production the table would be looked up for the model's text search,
    not for the whole question.
    """
    phrases = []
    for atom in ATOM.findall(sql or ""):
        for alternative in re.split(r"\s\|\s", atom):
            words = re.findall(r"[a-z][a-z0-9\-]*", re.sub(r":[AB]+", "", alternative).lower())
            phrase = " ".join(dict.fromkeys(words))
            if phrase and phrase not in phrases:
                phrases.append(phrase)
    return phrases


def phrase_keys(phrase: str, rows: dict) -> list[str]:
    toks = [t for t in NLP(phrase) if not (t.is_punct or t.is_space)]
    words = [t.lemma_.lower() if t.pos_ in NOUNISH else t.text.lower() for t in toks]
    found, covered = [], set()
    for size in (3, 2, 1):
        for i in range(len(words) - size + 1):
            span = set(range(i, i + size))
            key = " ".join(words[i:i + size])
            limit = KEY_MAX if size > 1 else KEY_MAX_ONE_WORD
            if span & covered or key not in rows or rows[key]["datasets"] > limit:
                continue
            found.append(key)
            covered |= span
    return found


def question_keys(sql: str, rows: dict) -> list[str]:
    keys = []
    for phrase in searched_phrases(sql):
        keys += [k for k in phrase_keys(phrase, rows) if k not in keys]
    return keys


def psql(sql: str) -> str:
    cmd = ["ssh", "HetznerServer_BidsEye",
           "docker exec -i -e PGOPTIONS='-c default_transaction_read_only=on' bids_postgres "
           "sh -c 'psql -U \"$POSTGRES_USER\" -d \"$POSTGRES_DB\" -At -F\"\t\" -v ON_ERROR_STOP=1 -f -'"]
    return subprocess.run(cmd, input=sql, capture_output=True, text=True, check=True).stdout


def main(table_json: str, out_json: str | None = None) -> None:
    rows = json.load(open(table_json))["rows"]
    truth = json.load(open(D + "gold/requests_truth.json"))["queries"]
    run = {r["id"]: r for r in json.load(open(D + "results/2026-11-17_livemergea_4f49468.json"))["results"]}
    gap = json.load(open(HERE + "data/gap.json"))
    judged = [q for q, v in truth.items() if v.get("scored", True) and v["method"] == "judged" and v["relevant"]]

    plan, parts = {}, []
    for q in judged:
        question = run[q]["question"]
        keys = question_keys(run[q].get("sql") or "", rows)
        mods = sorted({m for w, m in MODALITY.items() if w in question.lower().split()})
        for variant, (sources, min_list) in VARIANTS.items():
            terms = []
            for key in keys:
                picked = [t["term"] for t in rows[key]["terms"] if usable(t, sources, min_list)][:TERMS_PER_KEY]
                terms += picked
            queries = sorted({tsquery(t) for t in terms} - {None})
            plan[(q, variant)] = {"keys": keys, "terms": terms}
            if not queries:
                continue
            tsq = " | ".join(f"({x})" for x in queries).replace("'", "''")
            cond = "".join(f" AND EXISTS (SELECT 1 FROM bids_dataset_facets f WHERE f.dataset_id = d.id "
                           f"AND f.datatype = '{m}')" for m in mods)
            parts.append(f"SELECT '{q}', '{variant}', d.accession_id FROM bids_datasets d "
                         f"WHERE d.search_tsv @@ to_tsquery('english', '{tsq}'){cond}")
    hits = {k: set() for k in plan}
    if parts:
        for line in psql("\nUNION ALL\n".join(parts) + ";\n").splitlines():
            q, variant, acc = line.split("\t")
            hits[(q, variant)].add(acc)

    report = {}
    for variant in VARIANTS:
        T = Counter()
        per = []
        mean_b, mean_a = [], []
        for q, v in truth.items():
            rel = set(v["relevant"])
            if not v.get("scored", True) or not rel:
                continue
            ret = set(run[q]["returned"])
            h = hits.get((q, variant), set())
            g = set(gap.get(q, []))
            b = len(rel & ret)
            mean_b.append(b / len(rel))
            mean_a.append((b + len(g & h - ret)) / len(rel))
            if q not in judged:
                continue
            part, unsure = set(v["partially_relevant"]), set(v["unsure"])
            added = h - ret
            lab = Counter("rel" if a in rel else "part" if a in part else "unsure" if a in unsure else "not"
                          for a in added)
            T.update(lab)
            T["gap"] += len(g)
            T["gap_found"] += len(g & h)
            per.append({"request": q, "keys": plan[(q, variant)]["keys"], "n_terms": len(plan[(q, variant)]["terms"]),
                        "gap": len(g), "gap_found": len(g & h), "added": dict(lab)})
        report[variant] = {"gap_found": T["gap_found"], "gap": T["gap"],
                           "added_relevant": T["rel"], "added_partial": T["part"], "added_not": T["not"],
                           "added_unsure": T["unsure"],
                           "mean_recall_before": round(sum(mean_b) / len(mean_b), 4),
                           "mean_recall_after": round(sum(mean_a) / len(mean_a), 4), "requests": per}
        print(f"{variant:16} gap found {T['gap_found']:3}/{T['gap']}  added: relevant {T['rel']:3} partial {T['part']:3} "
              f"not {T['not']:4}  mean recall {sum(mean_b)/len(mean_b):.1%} -> {sum(mean_a)/len(mean_a):.1%}")
    if out_json:
        json.dump({"plan": {f"{q}|{v}": p for (q, v), p in plan.items()}, "report": report},
                  open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
