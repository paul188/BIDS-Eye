"""Ask the language model, per key, how dataset descriptions write the same thing.

Only the key words are sent (no dataset text, no counts). 40 keys per call,
temperature 0, the production model without fallback; every prompt and answer
is logged to CACHE_DIR/llm_terms.jsonl, and a rerun asks only for batches
without a complete answer.

Usage:
  GEMINI_API_KEY=... GEMINI_CALL_TIMEOUT_SECONDS=120 python3 llm_terms.py CACHE_DIR [--dry-run]
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend" / "llm"))

from llm_client import llm_generate  # noqa: E402

MODEL = "gemini-2.5-flash"
BATCH = 40
WORKERS = 4
MAX_TOKENS = 16384

SYSTEM = (
    "You help a full-text search over a catalogue of neuroimaging datasets (OpenNeuro, BIDS: "
    "MRI, fMRI, EEG, MEG, iEEG, PET and similar studies). Users type everyday or general words; "
    "dataset descriptions (README files) often name the same thing with the field's specific "
    "terms. You list those terms so the search can find such datasets too."
)

INSTRUCTIONS = """For each term below, list up to 8 words or short phrases (1 to 3 words) that a dataset description would write instead of the term, for exactly the same thing or for a specific kind of it:
- synonyms, abbreviations and their expansions, British and American spellings, hyphenated and joined forms;
- for a general term: the standard paradigms, tasks, stimuli, stimulus sets, measures, conditions or methods that are instances of it (for "working memory": "n-back", "Sternberg", "digit span").
Every listed word must by itself identify the thing. Do not list broader terms, merely related topics, general words ("participants", "brain", "study", "data"), or the term itself again.
Leave the list empty for a term that is too general, not a concept of this field, or has no such words.

Terms:
{terms}

Answer every term once, with the term exactly as given."""

SCHEMA = {
    "type": "object",
    "properties": {"terms": {"type": "array", "items": {
        "type": "object",
        "properties": {"term": {"type": "string"},
                       "alternatives": {"type": "array", "items": {"type": "string"}}},
        "required": ["term", "alternatives"]}}},
    "required": ["terms"],
}


def parsed(answer: str | None):
    try:
        value = json.loads(answer or "")
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) and isinstance(value.get("terms"), list) else None


def main(cache: str, dry_run: bool = False) -> None:
    cache = Path(cache)
    keys = json.load(open(cache / "keys.json"))
    surfaces = sorted({v["surface"].strip("() ") for v in keys.values()} - {""})
    batches = [surfaces[i:i + BATCH] for i in range(0, len(surfaces), BATCH)]
    if dry_run:
        print(f"[system]\n{SYSTEM}\n\n[prompt 1 of {len(batches)}]\n"
              + INSTRUCTIONS.format(terms="\n".join(f"- {t}" for t in batches[0])))
        return
    log_path = cache / "llm_terms.jsonl"
    done = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            row = json.loads(line)
            if parsed(row["answer"]) is not None:
                done.add(row["batch"])
    todo = [i for i in range(len(batches)) if i not in done]
    print(f"{len(batches)} batches, {len(todo)} to ask", file=sys.stderr)

    def ask(i: int) -> dict:
        prompt = INSTRUCTIONS.format(terms="\n".join(f"- {t}" for t in batches[i]))
        t0 = time.monotonic()
        try:
            answer = llm_generate(prompt, system=SYSTEM, temperature=0.0, models=[MODEL], json_schema=SCHEMA,
                                  use_fallback=False, max_tokens=MAX_TOKENS, purpose="synonym_table_benchmark")
        except Exception as e:  # logged and asked again on the next run
            answer = None
            print(f"batch {i}: {type(e).__name__}", file=sys.stderr)
        return {"batch": i, "model": MODEL, "terms": batches[i], "prompt": prompt, "system": SYSTEM,
                "answer": answer, "seconds": round(time.monotonic() - t0, 1)}

    with log_path.open("a") as log, ThreadPoolExecutor(WORKERS) as pool:
        for n, row in enumerate(pool.map(ask, todo), 1):
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            if n % 20 == 0:
                print(f"{n}/{len(todo)}", file=sys.stderr, flush=True)
    ok = sum(1 for line in log_path.read_text().splitlines() if parsed(json.loads(line)["answer"]))
    print(f"complete answers in log: {ok} of {len(batches)} batches", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], "--dry-run" in sys.argv)
