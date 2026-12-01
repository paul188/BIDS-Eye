#!/usr/bin/env python3
"""First reader for the gold answers: every catalogue dataset against every request.

    python3.10 flag_all.py --dry-run             # sizes only, no call
    python3.10 flag_all.py --pilot 80            # datasets with known answers, for flag_recall.py
    python3.10 flag_all.py [--limit N] [--workers 3] [--model sonnet]

Calls the Claude Code command line (`claude -p`), so it runs on the signed-in
Claude subscription. Each call starts empty: the fixed part (instructions and
the requests whose answers need reading) plus a few dataset cards. The model
names, per card, the requests the dataset might answer; a careful judge reads
those pairs later. Requests that recorded facts decide alone (method exact,
population) are left out.

Kept small on purpose: no tools, no settings, one turn, little thinking, requests
as numbered lines, answers as numbers.

Reads only the pairs that are still unread (reads.py): a dataset new since
the last crawl against every request, a request new to the gold against every
dataset. Each line of flagged_<model>.jsonl names the requests it was read
against ("read"), so an interrupted run resumes where it stopped. Nothing but
that file keeps what the model said.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "ingest" / "backfill"))
from answer_with_claude_cli import ClaudeCallError, call_claude  # noqa: E402  one copy of the call
import reads  # noqa: E402
GOLD = HERE.parent
WORK = GOLD.parent / "work" / "gold"

MODEL = "sonnet"
CARDS_PER_CALL = 8
CALL_MAX_CHARS = 45_000      # cards of one call together
README_MAX_CHARS = 8_000
ABSTRACT_MAX_CHARS = 2_000
LISTING_ROOT_ENTRIES = 25
LISTING_FOLDER_ENTRIES = 12
CHARS_PER_TOKEN = 4          # rough, for --dry-run only
THINKING_TOKENS = 4_000
ATTEMPTS = 3
STOP_AFTER_FAILED_CALLS = 3  # a usage limit fails every call: stop instead of hammering

ANSWER_LINE = re.compile(r"^\s*(ds\d+)\s*:\s*(-|[\d\s]*)\s*$")


class Method(str, Enum):
    """How a request's answers were decided (pipeline/spec.py)."""
    EXACT = "exact"
    POPULATION = "population"
    MIXED = "mixed"
    JUDGED = "judged"


NEEDS_READING = {Method.MIXED, Method.JUDGED}


class FlaggingFailedError(Exception):
    """The model gave no usable answer for a call's cards."""


def load_pipeline():
    """The gold pipeline's code, reading the fact dumps of the work folder."""
    sys.path.insert(0, str(GOLD / "pipeline"))
    import lib
    lib.G = str(WORK)
    import cards
    import spec
    return lib, cards, spec


def requests_to_read(spec) -> list[dict]:
    """Gold requests that need a reader, in file order; their position + 1 is their number."""
    gold = yaml.safe_load((GOLD / "requests_gold.yaml").read_text())["requests"]
    return [r for r in gold if Method(spec.BY_ID[r["id"]]["method"]) in NEEDS_READING]


def fixed_part(requests: list[dict]) -> str:
    """Same text in every call, so it is cached."""
    lines = []
    for number, request in enumerate(requests, 1):
        line = f"{number}. {request['question']} | relevant if: {request['relevant_if']}"
        if request.get("partially_if"):
            line += f" | partially if: {request['partially_if']}"
        lines.append(" ".join(line.split()))
    return (HERE / "FLAG_INSTRUCTIONS.md").read_text() + "\n## REQUESTS\n\n" + "\n".join(lines) + "\n"


def dataset_card(cards, datasets: dict, acc: str) -> str:
    """The judge's card without keyword passages, with a long README and shorter listings."""
    dataset = datasets[acc]
    card = cards.card(acc, [])
    for key in ("passages_around_keywords", "readme_head", "in_our_catalogue"):
        card.pop(key, None)
    card["description"] = dataset.get("description")
    card["readme"] = cards.clip(dataset.get("readme"), README_MAX_CHARS)
    primary = [p for p in dataset.get("papers") or [] if p.get("role") == "primary"][:2]
    if primary:
        card["primary_papers"] = [{"title": p.get("title"), "year": p.get("year"),
                                   "abstract": cards.clip(p.get("abstract"), ABSTRACT_MAX_CHARS)}
                                  for p in primary]
    listing = card.get("openneuro_file_listing")
    if listing:
        card["openneuro_file_listing"] = {
            key: value[:LISTING_ROOT_ENTRIES if key == "root_non_subject_entries" else LISTING_FOLDER_ENTRIES]
            if isinstance(value, list) else value
            for key, value in listing.items()}
    return json.dumps({k: v for k, v in card.items() if v}, ensure_ascii=False, separators=(",", ":"))


def group_cards(card_texts: dict[str, str], per_call: int) -> list[list[str]]:
    groups: list[list[str]] = [[]]
    size = 0
    for acc, text in card_texts.items():
        if groups[-1] and (len(groups[-1]) >= per_call or size + len(text) > CALL_MAX_CHARS):
            groups.append([])
            size = 0
        groups[-1].append(acc)
        size += len(text)
    return [group for group in groups if group]


def known_answers(requests: list[dict]) -> dict[str, set[str]]:
    """Per dataset: the read requests it is already labelled relevant or partially relevant for."""
    ids = {r["id"] for r in requests}
    out: dict[str, set[str]] = {}
    for line in (GOLD / "judgments.jsonl").open():
        j = json.loads(line)
        if j["query"] in ids and j["in_catalogue"] and j["label"] in ("relevant", "partially_relevant"):
            out.setdefault(j["acc"], set()).add(j["query"])
    return out


def read_answer(text: str, accs: list[str], n_requests: int) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for line in text.splitlines():
        match = ANSWER_LINE.match(line)
        if not match or match.group(1) not in accs:
            continue
        numbers = sorted({int(n) for n in match.group(2).replace("-", " ").split()})
        if any(not 1 <= n <= n_requests for n in numbers):
            raise FlaggingFailedError(f"unknown request number for {match.group(1)}")
        found[match.group(1)] = numbers
    missing = [acc for acc in accs if acc not in found]
    if missing:
        raise FlaggingFailedError(f"no answer line for {missing}")
    return found


def flag_cards(model: str, system_file: Path, cwd: str, accs: list[str],
               card_texts: dict[str, str], n_requests: int, thinking_tokens: int) -> tuple[dict[str, list[int]], dict]:
    message = "\n".join(card_texts[acc] for acc in accs)
    for _ in range(ATTEMPTS):
        try:
            answer = call_claude(model, system_file, cwd, message, thinking_tokens)
            usage = answer.get("usage") or {}
            tokens = {"input": usage.get("input_tokens", 0),
                      "cache_write": usage.get("cache_creation_input_tokens", 0),
                      "cache_read": usage.get("cache_read_input_tokens", 0),
                      "output": usage.get("output_tokens", 0)}
            return read_answer(answer.get("result") or "", accs, n_requests), tokens
        except (FlaggingFailedError, ClaudeCallError) as exc:
            problem = exc
    raise FlaggingFailedError(str(problem))


def dry_run(systems: dict[tuple[str, ...], str], card_texts: dict[str, str],
            calls: list[tuple[tuple[str, ...], list[str]]]) -> None:
    sizes = sorted(len(text) for text in card_texts.values())
    if not sizes:
        print("nothing to read: every dataset was read against every request")
        return
    total = sum(sizes)
    fixed = sum(len(systems[ids]) for ids, _ in calls)
    for ids, system in systems.items():
        n = sum(len(accs) for call_ids, accs in calls if call_ids == ids)
        print(f"{n} datasets against {len(ids)} requests: fixed part {len(system)} characters, "
              f"about {len(system) // CHARS_PER_TOKEN} tokens")
    print(f"datasets: {len(sizes)} in {len(calls)} calls")
    print(f"cards: median {sizes[len(sizes) // 2]} characters, largest {sizes[-1]}, "
          f"all together {total} (about {total // CHARS_PER_TOKEN} tokens)")
    print(f"whole run: about {(fixed + total) // CHARS_PER_TOKEN} input tokens, "
          f"of which {fixed // CHARS_PER_TOKEN} are the fixed parts")
    print(f"pairs screened: {sum(len(ids) * len(accs) for ids, accs in calls)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, help="read at most this many open datasets")
    ap.add_argument("--pilot", type=int, help="read this many datasets that have a known answer, evenly spread")
    ap.add_argument("--cards-per-call", type=int, default=CARDS_PER_CALL)
    ap.add_argument("--thinking-tokens", type=int, default=THINKING_TOKENS,
                    help="room for the model to reason before it answers; 0 = none")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="print sizes, call nothing")
    args = ap.parse_args()

    lib, cards, spec = load_pipeline()
    datasets, _ = lib.load()
    requests = {r["id"]: r for r in requests_to_read(spec)}
    seen = reads.screened()

    wanted = sorted(datasets)
    if args.pilot:
        with_answer = sorted(set(known_answers(list(requests.values()))) & set(datasets))
        wanted = with_answer[::max(1, len(with_answer) // args.pilot)][:args.pilot]
    unread = {acc: tuple(reads.unread_requests(seen, acc, list(requests))) for acc in wanted}
    todo = [acc for acc in wanted if unread[acc]][:args.limit]
    card_texts = {acc: dataset_card(cards, datasets, acc) for acc in todo}
    # One fixed part per set of unread requests: all of them for a new
    # dataset, only the new requests for a dataset read before.
    by_requests: dict[tuple[str, ...], list[str]] = {}
    for acc in todo:
        by_requests.setdefault(unread[acc], []).append(acc)
    systems = {ids: fixed_part([requests[query] for query in ids]) for ids in by_requests}
    calls = [(ids, group) for ids, accs in by_requests.items()
             for group in group_cards({acc: card_texts[acc] for acc in accs}, args.cards_per_call)]

    if args.dry_run:
        dry_run(systems, card_texts, calls)
        return

    out_path = HERE / f"flagged_{args.model}.jsonl"
    print(f"{len(wanted) - len(todo)} read, {len(todo)} to read in {len(calls)} calls with {args.model}", flush=True)
    spent = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
    failed = 0
    with tempfile.TemporaryDirectory() as empty_dir:
        system_files = {}
        for number, (ids, system) in enumerate(systems.items()):
            system_files[ids] = Path(empty_dir) / f"system_{number}.txt"
            system_files[ids].write_text(system)

        def work(call: tuple[tuple[str, ...], list[str]]) -> tuple[str, dict]:
            ids, accs = call
            if failed >= STOP_AFTER_FAILED_CALLS:
                return f"SKIPPED {accs[0]}…", {}
            try:
                flagged, tokens = flag_cards(args.model, system_files[ids], empty_dir, accs, card_texts, len(ids),
                                             args.thinking_tokens)
            except FlaggingFailedError as exc:
                return f"FAILED {accs[0]}… ({len(accs)} cards): {exc}", {}
            with out_path.open("a") as out:
                fcntl.flock(out, fcntl.LOCK_EX)
                for acc in accs:
                    out.write(json.dumps({"acc": acc, "flagged": [ids[n - 1] for n in flagged[acc]],
                                          "read": list(ids), "model": args.model}) + "\n")
            return (f"ok {accs[0]}… cards={len(accs)} requests={len(ids)} flags={sum(map(len, flagged.values()))} "
                    f"in={tokens['input']} cache_write={tokens['cache_write']} "
                    f"cache_read={tokens['cache_read']} out={tokens['output']}"), tokens

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for message, tokens in pool.map(work, calls):
                failed += message.startswith("FAILED")
                for key, value in tokens.items():
                    spent[key] += value
                print(message, flush=True)
    print(f"finished; {failed} calls failed (run again to retry them); tokens this run: {spent}")


if __name__ == "__main__":
    main()
