import json, re
D = "benchmarks/demand/"
truth = json.load(open(D + "gold/requests_truth.json"))["queries"]
runs = [json.load(open(D + f"results/2026-11-17_livemerge{x}_4f49468.json"))["results"] for x in "ab"]
runs = [{r["id"]: r for r in run} for run in runs]
ATOM = re.compile(r"(\w+)\.search_tsv\s*@@\s*TO_TSQUERY\('english',\s*'([^']*)'\)", re.I)
rows, meta = [], {}
for q, v in truth.items():
    if not v.get("scored", True) or v["method"] != "judged":
        continue
    rel = set(v["relevant"])
    # missed in both runs
    missed = rel - set(runs[0].get(q, {}).get("returned") or []) - set(runs[1].get(q, {}).get("returned") or [])
    if not missed:
        continue
    atoms = []
    for run in runs:
        for m in ATOM.finditer(run.get(q, {}).get("sql") or ""):
            if m.group(2) not in atoms:
                atoms.append(m.group(2))
    meta[q] = {"question": runs[0][q]["question"], "atoms": atoms, "missed": sorted(missed), "n_relevant": len(rel)}
json.dump(meta, open("misses.json", "w"), indent=1)
parts = []
for q, m in meta.items():
    for i, a in enumerate(m["atoms"]):
        a2 = a.replace("'", "''")
        ids = ",".join(f"'{x}'" for x in m["missed"])
        parts.append(f"SELECT '{q}' AS q, {i} AS atom, d.accession_id FROM bids_datasets d "
                     f"WHERE d.accession_id IN ({ids}) AND d.search_tsv @@ to_tsquery('english', '{a2}')")
sql = "\nUNION ALL\n".join(parts) + ";\n"
open("atoms.sql", "w").write(sql)
print(len(meta), "requests", sum(len(m["missed"]) for m in meta.values()), "missed in both runs", sum(len(m["atoms"]) for m in meta.values()), "atoms")
