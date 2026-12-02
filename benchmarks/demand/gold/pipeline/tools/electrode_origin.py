"""Template or measured: compare the EEG electrodes files of up to 4 subjects per dataset.

    python3 -I tools/electrode_origin.py            # writes electrode_origin.json next to f3.jsonl

Reads the files from OpenNeuro's public S3 bucket (latest version). Per dataset:
  template   the coordinates of every compared subject agree (median channel
             difference at most 1 % of the head size): a template layout
  measured   they differ by more than that
  unsettled  fewer than two subjects with readable coordinates
Datasets: every one whose f3 facts count an EEG electrodes file.
"""
import json, os, re, statistics, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

G = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUCKET = "https://s3.amazonaws.com/openneuro.org"
SUBJECTS_TRIED, FILES_COMPARED, TOLERANCE = 12, 4, 0.01


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read(2_000_000).decode("utf-8", "replace")
        except OSError:
            time.sleep(3 * (attempt + 1))
    raise OSError(f"no answer from {url}")


def listing(prefix, delimiter=None):
    keys, prefixes, token = [], [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, **({"delimiter": delimiter} if delimiter else {}),
             **({"continuation-token": token} if token else {})}
        x = get(BUCKET + "?" + urllib.parse.urlencode(q))
        keys += re.findall(r"<Key>([^<]*)</Key>", x)
        prefixes += re.findall(r"<Prefix>([^<]*)</Prefix>", x)[1:]
        m = re.search(r"<NextContinuationToken>([^<]*)<", x)
        if not m or len(keys) > 20000:
            return keys, prefixes
        token = m.group(1)


def coordinates(text):
    """{channel name: (x, y, z)} of the rows with numeric coordinates."""
    rows = [line.split("\t") for line in text.strip().splitlines()]
    head = [c.strip().lstrip("﻿").lower() for c in rows[0]] if rows else []
    if not {"name", "x", "y", "z"} <= set(head):
        return {}
    i = {c: head.index(c) for c in ("name", "x", "y", "z")}
    out = {}
    for r in rows[1:]:
        try:
            xyz = tuple(float(r[i[c]]) for c in "xyz")
        except (ValueError, IndexError):
            continue
        if all(v == v for v in xyz):
            out[r[i["name"]].strip()] = xyz
    return out


def origin(acc):
    _, subjects = listing(acc + "/", "/")
    files = []
    for s in [p for p in subjects if re.search(r"/sub-[^/]+/$", p)][:SUBJECTS_TRIED]:
        found = [k for k in listing(s)[0] if k.endswith("_electrodes.tsv")]
        if found:
            files.append(found[0])
        if len(files) >= FILES_COMPARED:
            break
    sets = [c for c in (coordinates(get(BUCKET + "/" + urllib.parse.quote(f))) for f in files) if c]
    if len(sets) < 2:
        return {"origin": "unsettled", "subjects_compared": len(sets)}
    first = sets[0]
    scale = max(abs(v) for xyz in first.values() for v in xyz) or 1.0
    differences = []
    for other in sets[1:]:
        common = set(first) & set(other)
        if len(common) < 0.5 * min(len(first), len(other)):     # names differ per subject: compare in file order
            pairs = list(zip(first.values(), other.values()))
        else:
            pairs = [(first[n], other[n]) for n in common]
        differences.append(statistics.median(max(abs(a - b) for a, b in zip(p, q)) for p, q in pairs) / scale)
    worst = max(differences)
    return {"origin": "measured" if worst > TOLERANCE else "template", "subjects_compared": len(sets),
            "median_difference_of_head_size": round(worst, 4)}


def main():
    accs = sorted(json.loads(l)["acc"] for l in open(f"{G}/f3.jsonl") if json.loads(l).get("n_eeg_electrodes"))
    def one(acc):
        try:
            return acc, origin(acc)
        except Exception as exc:                                    # network or parse failure: leave it unsettled
            return acc, {"origin": "unsettled", "error": str(exc)[:120]}
    with ThreadPoolExecutor(8) as pool:
        result = dict(pool.map(one, accs))
    with open(f"{G}/electrode_origin.json", "w") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    counts = {}
    for r in result.values():
        counts[r["origin"]] = counts.get(r["origin"], 0) + 1
    print(len(result), "datasets:", counts)


if __name__ == "__main__":
    main()
