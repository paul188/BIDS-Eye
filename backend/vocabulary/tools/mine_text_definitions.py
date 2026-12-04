#!/usr/bin/env python3
"""
backend/vocabulary/tools/mine_text_definitions.py
-------------------------------------------------
Other words from the catalogue's own texts. Where a dataset defines a short
form ("intracranial EEG (iEEG)") or names another word for something ("also
known as"), the pair is a candidate listing in the words authors really use.

    extract   find the pairs in the texts, with rules (no model)
    filter    leave out the pairs the vocabulary already has (no model)
    count     the search form and dataset count of each word, on a database
    triage    a basic model drops study-specific names and wrong extractions
    judge     two stronger models, each blind to the other, judge the rest
    draft     the pairs both judges accept, as a proposal YAML for review

    python backend/vocabulary/tools/mine_text_definitions.py extract TEXTS.jsonl OUT
    python backend/vocabulary/tools/mine_text_definitions.py filter OUT
    python backend/vocabulary/tools/mine_text_definitions.py count OUT --psql "<command that runs SQL from stdin>"
    python backend/vocabulary/tools/mine_text_definitions.py triage OUT --model claude:haiku
    python backend/vocabulary/tools/mine_text_definitions.py judge OUT --judges claude:sonnet,claude:opus
    python backend/vocabulary/tools/mine_text_definitions.py draft OUT

TEXTS.jsonl: one dataset per line, {"acc": ..., <text fields>}; --fields names
them (default name, description, readme, paper). Lines that are not JSON
objects (psql headers) are skipped.

Models: "claude:<model>" calls `claude -p` on the Claude subscription (no API
key is passed on); "gemini:<model>" goes through llm_client with the profile
synonym_expansion and that model. Every model step is resumable: answers are
appended per pair to OUT/<step>_<model>.jsonl and not asked again.

Nothing here changes the vocabulary. draft writes OUT/draft.yaml and
OUT/disagreements.jsonl for review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

TEXT_FIELDS = ("name", "description", "readme", "paper")
EXAMPLES_PER_PAIR = 3
CONTEXT_CHARS = 140
BATCH_SIZE = 25
STOP_AFTER_FAILED_IN_A_ROW = 3
CALL_TIMEOUT_SECONDS = 600
# An other word more datasets match is "too common" for the live search
# (backend/llm/preprocess/topics.py, _topic_max_matches).
TOO_COMMON = 90

_PAREN_RE = re.compile(r"\(([^()]{1,120})\)")
_WORD_RE = re.compile(r"\S+")
_ALSO_RE = re.compile(
    r"(?P<left>(?:[A-Za-z][\w'-]*\s+){0,3}[A-Za-z][\w'-]*)\s*,?\s*\(?\s*"
    r"(?:also\s+(?:known\s+as|called|referred\s+to\s+as|termed)|a\.?k\.?a\.?)\s+"
    r"[\"“']?(?P<right>[A-Za-z][\w'-]*(?:\s+[A-Za-z0-9][\w'-]*){0,3})",
    re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
# Links and markup are no words: "Norms (http://www.opendatacommons.org/...)".
_NOT_WORDS_RE = re.compile(r"https?:|www\.|://|[\[\]*<>{}|=_\\]")
_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})


# ── extract ────────────────────────────────────────────────────────────────────

def records(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                yield record


def looks_like_short_form(text: str) -> bool:
    """Schwartz & Hearst: up to two words, 2–10 characters, a letter, starting with a letter or digit."""
    text = text.strip()
    return (2 <= len(text) <= 10 and len(text.split()) <= 2 and text[0].isalnum()
            and any(c.isalpha() for c in text) and not text.replace(" ", "").isdigit())


def best_long_form(short: str, candidate: str) -> Optional[str]:
    """The shortest end of *candidate* whose characters spell *short* in order
    (Schwartz & Hearst 2003); the first character must start a word."""
    s, c = len(short) - 1, len(candidate) - 1
    while s >= 0:
        char = short[s].lower()
        if not char.isalnum():
            s -= 1
            continue
        while c >= 0 and (candidate[c].lower() != char
                          or (s == 0 and c > 0 and candidate[c - 1].isalnum())):
            c -= 1
        if c < 0:
            return None
        c -= 1
        s -= 1
    start = candidate.rfind(" ", 0, c + 1) + 1
    return candidate[start:].strip()


def _valid_pair(short: str, long: str) -> bool:
    if _NOT_WORDS_RE.search(short) or _NOT_WORDS_RE.search(long) or not long[:1].isalnum():
        return False
    words = long.split()
    if not words or long.lower() == short.lower() or len(long) <= len(short):
        return False
    if short.lower() in (w.lower().strip(",.;:") for w in words):
        return False
    return len(words) <= min(len(short) + 5, len(short) * 2)


def definitions_in(text: str) -> Iterator[Tuple[str, str, str, int]]:
    """(short, long, kind, position) for every definition in *text*."""
    for match in _PAREN_RE.finditer(text):
        inner = re.split(r"[;,]", match.group(1))[0].strip()
        before = text[max(0, match.start() - 200):match.start()].rstrip()
        if looks_like_short_form(inner):
            # "intracranial EEG (iEEG)"
            words = _WORD_RE.findall(before)
            window = words[-min(len(inner) + 5, len(inner) * 2):]
            long = best_long_form(inner, " ".join(window))
            if long and _valid_pair(inner, long):
                yield inner, long.strip(" ,.;:"), "short_form", match.start()
        else:
            # "iEEG (intracranial EEG)"
            words = _WORD_RE.findall(before)
            if words and looks_like_short_form(words[-1].strip(",.;:")):
                short = words[-1].strip(",.;:")
                long = best_long_form(short, inner)
                if long and long == inner and _valid_pair(short, long):
                    yield short, long, "short_form", match.start()
    for match in _ALSO_RE.finditer(text):
        left, right = _without_article(match.group("left")), match.group("right").strip(" .,;:\"”'")
        if left.lower() != right.lower():
            yield left, right, "also_known_as", match.start()


_ARTICLES = frozenset({"the", "a", "an", "this", "these", "that", "those", "its", "their"})


def _without_article(phrase: str) -> str:
    words = phrase.split()
    while len(words) > 1 and words[0].lower() in _ARTICLES:
        words = words[1:]
    return " ".join(words)


def _normal(text: str) -> str:
    """One space between words, straight quotes ("Parkinson’s" is listed as "Parkinson's")."""
    return _SPACE_RE.sub(" ", text.translate(_QUOTES)).strip()


def pair_id(short: str, long: str) -> str:
    return hashlib.sha1(f"{short}\x1f{long.lower()}".encode()).hexdigest()[:12]


def extract(texts: Path, fields: Sequence[str]) -> List[dict]:
    """Every pair, with the datasets that state it and a few example passages."""
    found: Dict[Tuple[str, str], dict] = {}
    for record in records(texts):
        acc = str(record.get("acc") or record.get("accession_id") or "")
        for name in fields:
            text = _normal(str(record.get(name) or ""))
            for short, long, kind, position in definitions_in(text):
                key = (short, long.lower())
                entry = found.setdefault(key, {"id": pair_id(short, long), "short": short, "long": long,
                                               "kind": kind, "datasets": [], "examples": []})
                if acc not in entry["datasets"]:
                    entry["datasets"].append(acc)
                    if len(entry["examples"]) < EXAMPLES_PER_PAIR:
                        start = max(0, position - CONTEXT_CHARS)
                        entry["examples"].append({"acc": acc, "field": name,
                                                  "text": text[start:position + CONTEXT_CHARS]})
    pairs = sorted(found.values(), key=lambda p: (-len(p["datasets"]), p["short"].lower(), p["long"].lower()))
    for pair in pairs:
        pair["n_datasets"] = len(pair["datasets"])
    return pairs


# ── filter ─────────────────────────────────────────────────────────────────────

@dataclass
class Vocabulary:
    """What the listings already know, as plain lookups (testable without the yaml)."""
    codes: Callable[[str], Set[Tuple[str, str]]]
    written_out: Callable[[str], List[str]]
    other_words: Callable[[str], List[str]]


def load_vocabulary() -> Vocabulary:
    import other_words
    import shorthands
    from yaml_to_llamaindex import group_db, leaf_codes_db

    def codes(term: str) -> Set[Tuple[str, str]]:
        """Codes the term names exactly: a leaf's, or every code of a group ("DBS", "MRI")."""
        key = _normal(term).lower()
        return {(category, code) for tables in (leaf_codes_db, group_db)
                for category, table in tables.items() for code in table.get(key, [])}

    return Vocabulary(codes=codes, written_out=shorthands.written_out, other_words=other_words.listed)


def status_of(pair: dict, vocabulary: Vocabulary) -> str:
    """listed (already known), code_lacks_short, code_lacks_long, conflict, or new."""
    short, long = pair["short"], pair["long"]
    if (long.lower() in (f.lower() for f in vocabulary.written_out(short))
            or short.lower() in (w.lower() for w in vocabulary.other_words(long))
            or long.lower() in (w.lower() for w in vocabulary.other_words(short))):
        return "listed"
    short_codes, long_codes = vocabulary.codes(short), vocabulary.codes(long)
    if short_codes and long_codes:
        return "listed" if short_codes & long_codes else "conflict"
    if long_codes:
        return "code_lacks_short"
    if short_codes:
        return "code_lacks_long"
    return "new"


def filter_pairs(pairs: List[dict], vocabulary: Vocabulary, min_datasets: int) -> Tuple[List[dict], List[dict]]:
    """(open pairs, left-out pairs), each with its status; left out = listed or too rare."""
    open_pairs, left_out = [], []
    for pair in pairs:
        pair["status"] = status_of(pair, vocabulary)
        pair["codes"] = sorted(f"{c}:{code}" for c, code in
                               vocabulary.codes(pair["short"]) | vocabulary.codes(pair["long"]))
        if pair["status"] == "listed" or pair["n_datasets"] < min_datasets:
            left_out.append(pair)
        else:
            open_pairs.append(pair)
    return open_pairs, left_out


# ── count ──────────────────────────────────────────────────────────────────────

def count_sql(words: Iterable[str]) -> str:
    """SQL that prints word, search form and dataset count, tab-separated."""
    values = ",".join("('" + w.replace("'", "''") + "')" for w in sorted(set(words)))
    return ("\\pset format unaligned\n\\pset tuples_only on\n\\pset fieldsep '\\t'\n"
            f"SELECT w, phraseto_tsquery('bidseye_english', w)::text, "
            f"(SELECT count(*) FROM bids_datasets d WHERE d.search_tsv @@ phraseto_tsquery('bidseye_english', w)) "
            f"FROM (VALUES {values}) AS t(w);\n")


def parse_counts(output: str) -> Dict[str, Tuple[str, int]]:
    counts = {}
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[2].strip().isdigit():
            counts[parts[0]] = (parts[1], int(parts[2]))
    return counts


_LEXEME_RE = re.compile(r"'[^']*'")


def count_flags(pair: dict, counts: Dict[str, Tuple[str, int]],
                written_counts: Optional[Dict[str, int]] = None) -> List[str]:
    """What the search makes of each word.

    <side>_too_common    more datasets than the live search allows for an other word
    <side>_loses_words   the search form keeps fewer words than were written:
                         "3.0 T" is searched as '3.0' and finds millimetres and years
    <side>_found_nowhere no dataset's indexed text has it (it may be in paper text only)
    <side>_no_search_form the search drops it as a stop word
    <side>_search_wider  its search form matches far more datasets than write the word
                         as it is (*written_counts*, case kept): "HADS" → 'had'
    same_search_form     both words are searched the same way: nothing to add
    """
    flags = []
    for side in ("short", "long"):
        form, n = counts.get(pair[side], ("", -1))
        pair[f"{side}_search_form"], pair[f"{side}_search_count"] = form, n
        if n == 0:
            flags.append(f"{side}_found_nowhere")
        elif n > TOO_COMMON:
            flags.append(f"{side}_too_common")
        written = [w for w in re.split(r"[\s-]+", pair[side]) if any(c.isalnum() for c in w)]
        if form and len(written) <= 3 and len(_LEXEME_RE.findall(form)) < len(written):
            flags.append(f"{side}_loses_words")
        if n >= 0 and not form:
            flags.append(f"{side}_no_search_form")  # a stop word ("ME", "AN")
        as_written = (written_counts or {}).get(pair[side])
        if as_written is not None and n > max(3 * as_written, as_written + 10):
            # The search form is another, common word: "HADS" is searched as 'had'.
            flags.append(f"{side}_search_wider")
    if pair.get("short_search_form") and pair.get("short_search_form") == pair.get("long_search_form"):
        flags.append("same_search_form")
    return flags


def written_counts(texts: Path, words: Iterable[str], fields: Sequence[str]) -> Dict[str, int]:
    """Datasets whose text has each word exactly as written (case kept, whole word)."""
    patterns = {w: re.compile(r"(?<![\w-])" + re.escape(w) + r"(?![\w-])") for w in set(words)}
    found: Dict[str, int] = defaultdict(int)
    for record in records(texts):
        text = " ".join(_normal(str(record.get(name) or "")) for name in fields)
        for word, pattern in patterns.items():
            if pattern.search(text):
                found[word] += 1
    return {word: found.get(word, 0) for word in patterns}


def cross_pair_flags(pairs: List[dict]) -> None:
    """Flags that need more than one pair, added to each pair's count_flags.

    shares_search_form   another pair's short form is searched (or listed) the
                         same way: "TACs" and "tACS", "gLMS" and "GLMs"
    short_two_meanings   the same short form stands for long forms with no word
                         in common: "AD" for Alzheimer's disease and axial diffusivity
    """
    by_key: Dict[str, List[dict]] = defaultdict(list)
    for pair in pairs:
        by_key[pair["short"].lower()].append(pair)
        form = pair.get("short_search_form")
        if form and form.strip("'").lower() != pair["short"].lower():
            by_key[form].append(pair)
    for group in by_key.values():
        shorts = {p["short"] for p in group}
        longs = [frozenset(_content_words(p["long"])) for p in group]
        for i, pair in enumerate(group):
            flags = pair.setdefault("count_flags", [])
            if len(shorts) > 1 and "shares_search_form" not in flags:
                flags.append("shares_search_form")
            if (len(shorts) == 1 and any(not (longs[i] & other) for other in longs)
                    and "short_two_meanings" not in flags):
                flags.append("short_two_meanings")


def _content_words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _ARTICLES and len(w) > 2]


def blocked(pair: dict, added: str) -> bool:
    """Whether adding the *added* side ("short" or "long") as an other word waits for review."""
    flags = pair.get("count_flags") or []
    if "same_search_form" in flags or "shares_search_form" in flags:
        return True
    if added == "short" and "short_two_meanings" in flags:
        return True  # a long form must not find every "AD"
    return any(f"{added}_{kind}" in flags
               for kind in ("too_common", "loses_words", "no_search_form", "search_wider"))


# ── models ─────────────────────────────────────────────────────────────────────

class ModelCallError(Exception):
    """A model gave no usable answer."""


def _claude(model: str) -> Callable[[str, str], str]:
    def call(system: str, message: str) -> str:
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}  # subscription, not a paid key
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            handle.write(system)
        try:
            done = subprocess.run(
                ["claude", "-p", "--model", model, "--system-prompt-file", handle.name, "--tools", "",
                 "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "",
                 "--no-session-persistence", "--output-format", "json"],
                input=message, capture_output=True, text=True, timeout=CALL_TIMEOUT_SECONDS,
                cwd=tempfile.gettempdir(), env=env)
            answer = json.loads(done.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            raise ModelCallError(type(exc).__name__) from exc
        finally:
            os.unlink(handle.name)
        if answer.get("is_error"):
            raise ModelCallError(str(answer.get("result") or answer.get("subtype"))[:300])
        return str(answer.get("result") or "")
    return call


def _gemini(model: str) -> Callable[[str, str], str]:
    def call(system: str, message: str) -> str:
        from llm_client import LLMAllFailedError, llm_generate
        try:
            return llm_generate(message, profile="synonym_expansion", system=system, models=[model],
                                purpose="mine_text_definitions")
        except LLMAllFailedError as exc:
            raise ModelCallError(str(exc)[:300]) from exc
    return call


def model_caller(spec: str) -> Callable[[str, str], str]:
    provider, _, model = spec.partition(":")
    if provider == "claude" and model:
        return _claude(model)
    if provider == "gemini" and model:
        return _gemini(model)
    raise SystemExit(f"model {spec!r}: give claude:<model> or gemini:<model>")


def json_list(answer: str) -> List[dict]:
    """The JSON list in *answer*, code fence or not."""
    start, end = answer.find("["), answer.rfind("]")
    if start < 0 or end < start:
        raise ModelCallError("no JSON list in the answer")
    try:
        items = json.loads(answer[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ModelCallError("answer is not JSON") from exc
    return [item for item in items if isinstance(item, dict)]


TRIAGE_SYSTEM = """You sort candidate word pairs for the search index of a catalogue of
neuroimaging datasets (MRI, EEG, MEG, iEEG, PET). Each pair was found where a
dataset text defines a short form or names another word for something.

Keep a pair when both words are terms a researcher could search for: methods,
modalities, sequences, tasks, stimuli, measures, diagnoses, anatomy, populations,
software, standard scales. Drop it when it is the name of one study, cohort,
group, condition label or variable of this dataset only ("Session A (SA)",
"Group 1 (G1)"), when the extraction is wrong (the long form does not spell out
the short form, or is cut off), or when it is a unit, a number or a reference.

Answer with a JSON list only: [{"id": "...", "keep": true|false, "why": "a few words"}]"""

JUDGE_SYSTEM = """You judge candidate word pairs for the search index of a catalogue of
neuroimaging datasets (MRI, EEG, MEG, iEEG, PET). If a pair is accepted, a search
for either word also finds datasets that use only the other word, every time.

For each pair say what the second word is to the first:
  same         the same thing in this field (a short form and its written-out form,
               or a true synonym)
  narrower     a specific kind of the first
  broader      a more general term
  related      connected but not the same thing
  wrong        not a correct pair (bad extraction, study-specific name, unit)
Also say whether the short form, on its own, usually means something else in
neuroimaging or medicine ("ambiguous": true/false), as for "MT" (magnetization
transfer or middle temporal area) or "PD" (Parkinson's disease or proton density).
Use the example passages; do not rely on the counts alone.

Answer with a JSON list only:
[{"id": "...", "relation": "same|narrower|broader|related|wrong", "ambiguous": false, "why": "one sentence"}]"""


def pair_message(pairs: Sequence[dict]) -> str:
    lines = []
    for pair in pairs:
        lines.append(json.dumps({
            "id": pair["id"], "first": pair["long"], "second": pair["short"],
            "found_as": pair["kind"], "datasets_stating_it": pair["n_datasets"],
            "examples": [e["text"] for e in pair["examples"]],
        }, ensure_ascii=False))
    return "Pairs, one JSON object per line:\n" + "\n".join(lines)


def answers_path(out: Path, step: str, spec: str) -> Path:
    return out / f"{step}_{spec.replace(':', '-')}.jsonl"


def read_answers(path: Path) -> Dict[str, dict]:
    answers: Dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                answers[str(item.get("id"))] = item
    return answers


def ask(pairs: List[dict], step: str, system: str, spec: str, out: Path,
        call: Optional[Callable[[str, str], str]] = None) -> Dict[str, dict]:
    """Every pair's answer from one model, asked in batches; answered pairs are not asked again."""
    path = answers_path(out, step, spec)
    answers = read_answers(path)
    todo = [p for p in pairs if p["id"] not in answers]
    call = call or model_caller(spec)
    failed = 0
    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start:start + BATCH_SIZE]
        wanted = {p["id"] for p in batch}
        try:
            items = [i for i in json_list(call(system, pair_message(batch))) if str(i.get("id")) in wanted]
        except ModelCallError as exc:
            failed += 1
            print(f"{step} {spec}: batch {start // BATCH_SIZE + 1} failed: {exc}", file=sys.stderr)
            if failed >= STOP_AFTER_FAILED_IN_A_ROW:
                print(f"{step} {spec}: {failed} failures in a row; stopping (run again later)", file=sys.stderr)
                break
            continue
        failed = 0
        with open(path, "a", encoding="utf-8") as handle:
            for item in items:
                item["id"] = str(item["id"])
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                answers[item["id"]] = item
        print(f"{step} {spec}: {len(answers)} of {len(pairs)} answered", file=sys.stderr)
    return answers


# ── draft ──────────────────────────────────────────────────────────────────────

BOTH, SHORT_TO_LONG = "both", "short_to_long"


def decide(pair: dict, verdicts: Sequence[Optional[dict]]) -> str:
    """accept (both directions), short_to_long, reject, disagree or unjudged, from the judges.

    An ambiguous short form ("ACC": anterior cingulate cortex, accuracy,
    accelerometer) may be written out, but a long form must not find every
    dataset that writes it: short_to_long.
    """
    answered = [v for v in verdicts if v is not None]
    if len(answered) < len(verdicts):
        return "unjudged"
    relations = {v.get("relation") for v in answered}
    if relations == {"same"}:
        return SHORT_TO_LONG if any(bool(v.get("ambiguous")) for v in answered) else "accept"
    if "same" not in relations:
        return "reject"
    return "disagree"


def directions(decision: str, review: Optional[dict] = None) -> Optional[str]:
    """The directions a pair may be listed in (BOTH or SHORT_TO_LONG), or None.

    *review* is the blind reviewer's verdict (keep, long_only, drop, variant):
    it can only narrow what the judges decided, never widen it.
    """
    allowed = {"accept": BOTH, SHORT_TO_LONG: SHORT_TO_LONG}.get(decision)
    if allowed is None or review is None:
        return allowed
    verdict = review.get("verdict")
    if verdict == "keep":
        return allowed
    if verdict == "long_only" and review.get("safe_direction", SHORT_TO_LONG) == SHORT_TO_LONG:
        return SHORT_TO_LONG
    return None


def draft(pairs: List[dict], decisions: Dict[str, str],
          reviews: Optional[Dict[str, dict]] = None) -> Dict[str, Dict[str, List[str]]]:
    """Accepted pairs by the listing they would go to.

    short_to_long: a shorthand lists its long form, or a code gets the short
    form as a synonym (a request that types it finds the code). long_to_short:
    the long form lists the short form as an other word. Each direction is
    also held back by the count flags of the word it adds (blocked).
    """
    sections: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        allowed = directions(decisions.get(pair["id"], ""),
                             None if reviews is None else reviews.get(pair["id"], {"verdict": "unreviewed"}))
        if allowed is None:
            continue
        short, long, status = pair["short"], pair["long"], pair["status"]
        if status == "conflict":
            continue  # the two words name different codes: a person decides
        long_to_short = allowed == BOTH
        if status == "code_lacks_short":
            if not blocked(pair, "short"):
                sections["synonyms to add to a code (type 2, abbreviation)"][" ".join(pair["codes"])].append(short)
        elif status == "code_lacks_long":
            if not blocked(pair, "long"):
                sections["synonyms to add to a code (type 1, exact)"][" ".join(pair["codes"])].append(long)
        elif pair["kind"] == "short_form":
            if not blocked(pair, "long"):
                sections["shorthands.yaml"][short].append(long)
            if long_to_short and not blocked(pair, "short"):
                sections["other_words"][long.lower()].append(short)
        elif long_to_short:
            if not blocked(pair, "short"):
                sections["other_words"][long.lower()].append(short)
            if not blocked(pair, "long"):
                sections["other_words"][short.lower()].append(long)
    return {name: {k: sorted(set(v)) for k, v in entries.items()} for name, entries in sections.items()}


# ── command line ───────────────────────────────────────────────────────────────

def _write_jsonl(path: Path, items: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("extract")
    p.add_argument("texts", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fields", default=",".join(TEXT_FIELDS))
    p = steps.add_parser("filter")
    p.add_argument("out", type=Path)
    p.add_argument("--min-datasets", type=int, default=2)
    p = steps.add_parser("count")
    p.add_argument("out", type=Path)
    p.add_argument("--psql", required=True, help="shell command that runs SQL from stdin, read-only")
    p.add_argument("--texts", type=Path, help="the TEXTS.jsonl of extract: also count words as written")
    p.add_argument("--fields", default=",".join(TEXT_FIELDS[:3]),
                   help="fields the search indexes (paper text is searched separately)")
    p = steps.add_parser("triage")
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="claude:haiku")
    p = steps.add_parser("judge")
    p.add_argument("out", type=Path)
    p.add_argument("--triage-model", default="claude:haiku")
    p.add_argument("--judges", default="claude:sonnet,claude:opus")
    p = steps.add_parser("draft")
    p.add_argument("out", type=Path)
    p.add_argument("--triage-model", default="claude:haiku")
    p.add_argument("--judges", default="claude:sonnet,claude:opus")
    p.add_argument("--review", type=Path,
                   help="a blind reviewer's verdicts (jsonl: id, verdict keep|long_only|drop|variant)")
    args = parser.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.step == "extract":
        pairs = extract(args.texts, [f.strip() for f in args.fields.split(",") if f.strip()])
        _write_jsonl(out / "pairs.jsonl", pairs)
        print(f"{len(pairs)} pairs, {sum(p['n_datasets'] >= 2 for p in pairs)} stated by 2 or more datasets")
    elif args.step == "filter":
        open_pairs, left_out = filter_pairs(_read_jsonl(out / "pairs.jsonl"), load_vocabulary(), args.min_datasets)
        _write_jsonl(out / "open.jsonl", open_pairs)
        _write_jsonl(out / "left_out.jsonl", left_out)
        by_status: Dict[str, int] = defaultdict(int)
        for pair in open_pairs + left_out:
            by_status[pair["status"]] += 1
        print(f"{len(open_pairs)} open, {len(left_out)} left out; by status {dict(by_status)}")
    elif args.step == "count":
        pairs = _read_jsonl(out / "open.jsonl")
        sql = count_sql([p["short"] for p in pairs] + [p["long"] for p in pairs])
        done = subprocess.run(args.psql, shell=True, input=sql, capture_output=True, text=True, check=True)
        counts = parse_counts(done.stdout)
        as_written = (written_counts(args.texts, [p["short"] for p in pairs] + [p["long"] for p in pairs],
                                     [f.strip() for f in args.fields.split(",") if f.strip()])
                      if args.texts else None)
        for pair in pairs:
            pair["count_flags"] = count_flags(pair, counts, as_written)
        cross_pair_flags(pairs)
        _write_jsonl(out / "open.jsonl", pairs)
        print(f"{len(counts)} words counted; {sum(bool(p['count_flags']) for p in pairs)} pairs flagged")
    elif args.step == "triage":
        pairs = _read_jsonl(out / "open.jsonl")
        answers = ask(pairs, "triage", TRIAGE_SYSTEM, args.model, out)
        print(f"{sum(bool(a.get('keep')) for a in answers.values())} of {len(answers)} kept by {args.model}")
    elif args.step in ("judge", "draft"):
        pairs = _read_jsonl(out / "open.jsonl")
        triaged = read_answers(answers_path(out, "triage", args.triage_model))
        # Without a triage run every open pair goes to the judges.
        kept = [p for p in pairs if triaged.get(p["id"], {}).get("keep")] if triaged else pairs
        judges = [j.strip() for j in args.judges.split(",") if j.strip()]
        if args.step == "judge":
            for spec in judges:  # one after the other; no judge sees another's answers
                ask(kept, "judge", JUDGE_SYSTEM, spec, out)
            return 0
        verdicts = [read_answers(answers_path(out, "judge", spec)) for spec in judges]
        decisions = {p["id"]: decide(p, [v.get(p["id"]) for v in verdicts]) for p in kept}
        reviews = read_answers(args.review) if args.review else None
        sections = draft(kept, decisions, reviews)
        import yaml
        (out / "draft.yaml").write_text(
            "# DRAFT from mine_text_definitions.py: not reviewed, not live.\n"
            + yaml.safe_dump(sections, allow_unicode=True, sort_keys=True, width=110), encoding="utf-8")
        _write_jsonl(out / "disagreements.jsonl",
                     ({**p, "verdicts": [v.get(p["id"]) for v in verdicts],
                       "review": (reviews or {}).get(p["id"])}
                      for p in kept if decisions[p["id"]] in ("disagree", "reject")
                      and (reviews or {}).get(p["id"], {}).get("verdict") in ("keep", "long_only", None)))
        tally: Dict[str, int] = defaultdict(int)
        for decision in decisions.values():
            tally[decision] += 1
        print(f"{len(kept)} pairs judged by {', '.join(judges)}: {dict(tally)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
