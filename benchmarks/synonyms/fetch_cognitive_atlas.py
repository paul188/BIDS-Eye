"""Download every Cognitive Atlas task and concept with its relations (API v-alpha).

Run inside the cache folder that holds task.json and concept.json (the list
endpoints https://www.cognitiveatlas.org/api/v-alpha/task and .../concept);
writes task/<id>.json and concept/<id>.json. Files already there are skipped,
so it resumes where it stopped. About 0.8 items per second.

    cd ~/.cache/bidseye_synonyms/ca && python3 <repo>/benchmarks/synonyms/fetch_cognitive_atlas.py
"""
import json, os, time, urllib.request
for kind in ("task", "concept"):
    os.makedirs(kind, exist_ok=True)
    for item in json.load(open(f"{kind}.json")):
        path = f"{kind}/{item['id']}.json"
        if os.path.exists(path) and os.path.getsize(path) > 100:
            continue
        url = f"https://www.cognitiveatlas.org/api/v-alpha/{kind}?id={item['id']}"
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "bids-eye-research"})
                data = urllib.request.urlopen(req, timeout=60).read()
                json.loads(data)
                open(path, "wb").write(data)
                break
            except Exception as e:
                time.sleep(3)
        time.sleep(0.25)
    print(kind, len(os.listdir(kind)), flush=True)
