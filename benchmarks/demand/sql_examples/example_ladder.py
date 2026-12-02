"""Which few-shot examples the SQL model sees, level by level.

The SQL model writes a query only for plans the compiler declines
(backend/services/translate/text_to_sql.py). It then sees five examples
picked from few_shot_examples.json. This file says what it sees instead, from
a perfect example down to none, so a run per level shows how much the
examples matter. ladder.yaml holds the hand-written parts.

    reference   no model call: the reference SQL itself. The ceiling a
                perfect answer reaches on the gold, and the check that the
                reference SQL is right.
    exact       the request itself with its reference SQL, then today's picks
    same_shape  ladder.yaml's examples with the same SQL shape and other
                values (another diagnosis, another threshold), then today's
                picks
    partial     ladder.yaml's examples that share only part of the shape,
                then today's picks
    production  today's picks: what the live search shows
    unrelated   today's picker, choosing only from families the plan does
                not ask for
    none        no examples

The hand-written examples come first and today's picks fill up to the same
five, so the levels differ in how good the best example is, not in how many
there are. Nothing here imports the backend: the caller passes today's picker.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

LADDER = Path(__file__).resolve().parent / "ladder.yaml"
LEVELS = ("reference", "exact", "same_shape", "partial", "production", "unrelated", "none")
# The levels whose examples ladder.yaml gives.
HAND_WRITTEN = {"same_shape", "partial"}
SHOWN = 5   # what text_to_sql passes to pick_examples

# pick(pool, families) -> examples, with the rest of today's arguments bound by the caller.
Picker = Callable[[Dict[str, List[dict]], Sequence[str]], List[dict]]


class LadderError(ValueError):
    """ladder.yaml is not what this file expects."""


def load(path: Path = LADDER) -> Dict[str, Dict[str, Any]]:
    """The ladder by request id, checked."""
    import yaml
    data = yaml.safe_load(Path(path).read_text())
    requests = {entry["id"]: entry for entry in data["requests"]}
    if len(requests) != len(data["requests"]):
        raise LadderError("a request id is given twice")
    for rid, entry in requests.items():
        check_entry(rid, entry)
    return requests


def check_entry(rid: str, entry: Dict[str, Any]) -> None:
    for key in ("question", "reference_sql"):
        if not str(entry.get(key) or "").strip():
            raise LadderError(f"{rid}: no {key}")
    _check_sql(rid, "reference_sql", entry["reference_sql"])
    for level in sorted(HAND_WRITTEN):
        examples = entry.get(level) or []
        if not examples:
            raise LadderError(f"{rid}: no {level} examples")
        if len(examples) > SHOWN:
            raise LadderError(f"{rid}: {len(examples)} {level} examples, at most {SHOWN} are shown")
        for n, example in enumerate(examples):
            if set(example) - {"question", "sql", "note"} or not example.get("question"):
                raise LadderError(f"{rid}: {level} example {n} needs question and sql (and an optional note)")
            if example["question"].strip().lower() == entry["question"].strip().lower():
                raise LadderError(f"{rid}: {level} example {n} is the request itself; that is level exact")
            _check_sql(rid, f"{level} example {n}", example.get("sql") or "")


def _check_sql(rid: str, what: str, sql: str) -> None:
    # The form few_shot_examples.json uses: the projection is filled in later.
    if not sql.lstrip().upper().startswith("SELECT {{COLS}}"):
        raise LadderError(f"{rid}: {what} must start with SELECT {{{{COLS}}}}")


def examples_for(level: str, entry: Optional[Dict[str, Any]], pool: Dict[str, List[dict]],
                 families: Sequence[str], pick: Picker) -> List[dict]:
    """The examples of *level* for one request, in the form pick_examples returns.

    entry is the request's ladder entry (None outside the ladder: today's picks).
    """
    if level not in LEVELS:
        raise LadderError(f"unknown level {level!r}; one of {', '.join(LEVELS)}")
    if level == "none":
        return []
    if level == "unrelated":
        others = {family: examples for family, examples in pool.items() if family not in set(families)}
        return pick(others, sorted(others))[:SHOWN]
    today = pick(pool, families)
    if level in ("production", "reference") or entry is None:
        return today[:SHOWN]
    if level == "exact":
        first = [{"question": entry["question"], "sql": entry["reference_sql"]}]
    else:
        first = [{"question": e["question"], "sql": e["sql"]} for e in entry[level]]
    shown = {e["question"].strip().lower() for e in first}
    rest = [e for e in today if e["question"].strip().lower() not in shown]
    return (first + rest)[:SHOWN]
