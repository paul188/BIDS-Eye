#!/usr/bin/env python3
"""Read recording details from OpenNeuro's public S3 bucket for every catalogue dataset.

    python3 fetch_files.py            # writes files_checked.jsonl (resumable)
    python3 fetch_files.py --merge    # writes cards_judge.jsonl = cards + files_checked

Per dataset: the root listing, the number of subject folders, the file names
of the first subject (run, session and subject labels folded), and from that
subject the first channels.tsv, recording sidecar (*_eeg/meg/ieeg.json) and
events.tsv of each recording type. The judges read these next to the card,
so questions about channels, sampling rates, references, calibration files
or events are decided from the files, not guessed.

The bucket holds the current snapshot, the cards the 2026-11-14 one; a
dataset changed since then can differ a little.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUCKET = "https://s3.amazonaws.com/openneuro.org"
FILE_URL = "https://s3.amazonaws.com/openneuro.org/{}"
MAX_SUBJECT_KEYS = 4000
RECORDING_TYPES = ("eeg", "meg", "ieeg")
SIDECAR_KEYS = (
    "TaskName", "SamplingFrequency", "PowerLineFrequency", "RecordingDuration", "RecordingType",
    "EEGReference", "iEEGReference", "EEGGround", "EEGPlacementScheme", "iEEGPlacementScheme",
    "iEEGElectrodeGroups", "EEGChannelCount", "ECOGChannelCount", "SEEGChannelCount", "MEGChannelCount",
    "MEGREFChannelCount", "EOGChannelCount", "ECGChannelCount", "EMGChannelCount", "MiscChannelCount",
    "TriggerChannelCount", "Manufacturer", "ManufacturersModelName", "CapManufacturer", "CapManufacturersModelName",
    "ContinuousHeadLocalization", "HeadCoilFrequency", "DewarPosition", "ElectricalStimulation",
    "SoftwareFilters", "HardwareFilters", "SubjectArtefactDescription", "InstitutionName")
TEXT_MAX = 300


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "gold-check"}), timeout=60) as r:
        return r.read()


def listing(prefix: str, delimiter: str | None = None, max_keys: int = MAX_SUBJECT_KEYS) -> tuple[list[str], list[str]]:
    keys, prefixes, token = [], [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if delimiter:
            query["delimiter"] = delimiter
        if token:
            query["continuation-token"] = token
        xml = get(BUCKET + "?" + urllib.parse.urlencode(query)).decode()
        keys += re.findall(r"<Key>([^<]*)</Key>", xml)
        prefixes += re.findall(r"<Prefix>([^<]*/)</Prefix>", xml)[1:] if delimiter else []
        match = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", xml)
        if not match or len(keys) >= max_keys:
            return keys, prefixes
        token = match.group(1)


def fold(name: str) -> str:
    """A file name with its subject, session and run labels replaced, so runs collapse."""
    name = re.sub(r"sub-[^_/]+", "sub-*", name)
    name = re.sub(r"ses-[^_/]+", "ses-*", name)
    return re.sub(r"run-[^_/]+", "run-*", name)


def clip(value):
    if isinstance(value, str) and len(value) > TEXT_MAX:
        return value[:TEXT_MAX] + "…"
    if isinstance(value, (list, dict)):
        text = json.dumps(value, ensure_ascii=False)
        return value if len(text) <= TEXT_MAX else text[:TEXT_MAX] + "…"
    return value


def channels_summary(tsv: str) -> dict:
    lines = [line.split("\t") for line in tsv.strip().splitlines()]
    header, rows = lines[0], lines[1:]
    column = {name: i for i, name in enumerate(header)}
    types: dict[str, int] = {}
    for row in rows:
        kind = row[column["type"]] if "type" in column and len(row) > column["type"] else "?"
        types[kind] = types.get(kind, 0) + 1
    names = [row[0] for row in rows]
    return {"n": len(rows), "types": types, "names": names[:300], "columns": header,
            "status_bad": sum(1 for row in rows if "status" in column and len(row) > column["status"]
                              and row[column["status"]].strip().lower() == "bad")}


def check(acc: str) -> dict:
    root_keys, subject_dirs = listing(f"{acc}/", delimiter="/")
    subjects = sorted(p for p in subject_dirs if re.match(rf"{acc}/sub-[^/]+/$", p))
    result = {"acc": acc, "n_subject_folders": len(subjects),
              "root_files": [k.split("/", 1)[1] for k in root_keys][:40],
              "root_folders": [p.split("/", 1)[1] for p in subject_dirs if p not in subjects][:20]}
    if not subjects:
        return result
    keys, _ = listing(subjects[0])
    rel = [k.split("/", 1)[1] for k in keys]
    patterns = sorted({fold(k) for k in rel})
    result["first_subject"] = subjects[0].split("/")[1].rstrip("/")
    result["first_subject_file_patterns"] = patterns[:80]
    for kind in RECORDING_TYPES:
        in_kind = [k for k in keys if f"/{kind}/" in k]
        if not in_kind:
            continue
        found = {}
        sidecar = next((k for k in in_kind if k.endswith(f"_{kind}.json")), None)
        if sidecar:
            data = json.loads(get(FILE_URL.format(sidecar)))
            found["sidecar"] = {k: clip(data[k]) for k in SIDECAR_KEYS if k in data}
        channels = next((k for k in in_kind if k.endswith("_channels.tsv")), None)
        if channels:
            found["channels"] = channels_summary(get(FILE_URL.format(channels)).decode("utf-8", "replace"))
        events = next((k for k in in_kind if k.endswith("_events.tsv")), None)
        if events:
            lines = get(FILE_URL.format(events)).decode("utf-8", "replace").splitlines()
            found["events_head"] = [line[:200] for line in lines[:6]]
            found["events_rows"] = len(lines) - 1
        result[kind] = found
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out_path = HERE / "files_checked.jsonl"
    cards = [json.loads(line) for line in (HERE / "cards.jsonl").open()]

    if args.merge:
        checked = {r["acc"]: r for r in map(json.loads, out_path.open())}
        with (HERE / "cards_judge.jsonl").open("w") as out:
            for card in cards:
                files = {k: v for k, v in checked.get(card["acc"], {}).items() if k != "acc"}
                if files:
                    card["files_checked_on_openneuro"] = files
                out.write(json.dumps(card, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(f"{len(cards)} cards, {sum(c['acc'] in checked for c in cards)} with files checked")
        return

    done = {r["acc"] for r in map(json.loads, out_path.open())} if out_path.exists() else set()
    todo = [c["acc"] for c in cards if c["acc"] not in done]
    print(f"{len(done)} done, {len(todo)} to check", flush=True)

    def work(acc: str) -> str:
        try:
            record = check(acc)
        except Exception as exc:  # one dataset's failure must not stop the others; it is retried next run
            return f"FAILED {acc}: {type(exc).__name__}: {exc}"
        with out_path.open("a") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        return f"ok {acc} " + " ".join(k for k in RECORDING_TYPES if k in record)

    with ThreadPoolExecutor(args.workers) as pool:
        for line in pool.map(work, todo):
            print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
