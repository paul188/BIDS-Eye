"""Block or event-related, from the events files: python3 -I tools/event_design.py <accessions file> <out json>

Reads the task events files of the first 2 subjects (first session) from OpenNeuro's
public S3 bucket. Per task (rest excluded), over its runs:
  block          median event duration of at least 8 s, or the same trial_type
                 repeated in runs of 4 or more on average (stimuli grouped in blocks)
  event_related  median duration under 6 s and trial types alternating (runs under 2)
  unsettled      anything else, or no trial_type and no duration
The dataset: block if any task is block, else event_related if any task is, else unsettled.
"""
import json, re, statistics, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from electrode_origin import BUCKET, get, listing     # noqa: E402
import urllib.parse                                     # noqa: E402

BLOCK_SECONDS, EVENT_SECONDS, BLOCK_RUN, EVENT_RUN = 8.0, 6.0, 4.0, 2.0


def events(text):
    rows = [line.split("\t") for line in text.strip().splitlines()]
    if len(rows) < 3:
        return None
    head = [c.strip().lower() for c in rows[0]]
    def col(name):
        return [r[head.index(name)].strip() if name in head and head.index(name) < len(r) else "" for r in rows[1:]]
    onset = col("onset")
    order = sorted(range(len(onset)), key=lambda i: float(onset[i]) if re.match(r"^-?[\d.]+$", onset[i]) else 1e9)
    durations = [float(x) for x in col("duration") if re.match(r"^[\d.]+$", x)]
    kinds = [col("trial_type")[i] for i in order] if "trial_type" in head else []
    runs = []
    for k in kinds:
        if runs and runs[-1][0] == k:
            runs[-1][1] += 1
        else:
            runs.append([k, 1])
    return {"median_duration": statistics.median(durations) if durations else None,
            "mean_run": statistics.mean(n for _, n in runs) if len(runs) > 1 else None}


def task_design(stats):
    dur = [s["median_duration"] for s in stats if s["median_duration"] is not None]
    run = [s["mean_run"] for s in stats if s["mean_run"] is not None]
    d, r = (statistics.median(dur) if dur else None), (statistics.median(run) if run else None)
    if (d is not None and d >= BLOCK_SECONDS) or (r is not None and r >= BLOCK_RUN):
        return "block"
    if d is not None and d < EVENT_SECONDS and r is not None and r < EVENT_RUN:
        return "event_related"
    return "unsettled"


def design(acc):
    _, subjects = listing(acc + "/", "/")
    per_task = {}
    for s in [p for p in subjects if re.search(r"/sub-[^/]+/$", p)][:2]:
        keys = [k for k in listing(s)[0] if re.search(r"/func/[^/]*_events\.tsv$", k)]
        sessions = sorted({m.group(0) for k in keys for m in [re.search(r"ses-[^/_]+", k)] if m})
        keys = [k for k in keys if not sessions or sessions[0] in k]
        for k in keys[:12]:
            task = (re.search(r"task-([^_]+)", k) or [None, "?"])[1]
            if re.search(r"rest", task, re.I):
                continue
            e = events(get(BUCKET + "/" + urllib.parse.quote(k)))
            if e:
                per_task.setdefault(task, []).append(e)
    tasks = {t: task_design(v) for t, v in per_task.items()}
    kinds = set(tasks.values())
    verdict = "block" if "block" in kinds else "event_related" if "event_related" in kinds else "unsettled"
    return {"design": verdict, "tasks": tasks}


def main():
    accs = [l.split("\t")[0].strip() for l in open(sys.argv[1]) if l.strip()]
    def one(acc):
        try:
            return acc, design(acc)
        except Exception as exc:
            return acc, {"design": "unsettled", "error": str(exc)[:120]}
    with ThreadPoolExecutor(8) as pool:
        result = dict(pool.map(one, accs))
    json.dump(result, open(sys.argv[2], "w"), indent=1, sort_keys=True)
    counts = {}
    for r in result.values():
        counts[r["design"]] = counts.get(r["design"], 0) + 1
    print(len(result), "datasets:", counts)


if __name__ == "__main__":
    main()
