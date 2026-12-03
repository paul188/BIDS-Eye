"""Other words from the catalogue's own texts (backend/vocabulary/tools/mine_text_definitions.py):
the rules that find a definition, the filter against the listings, and how
two blind judges' answers become a draft."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "mine_text_definitions", ROOT / "backend" / "vocabulary" / "tools" / "mine_text_definitions.py")
mine = importlib.util.module_from_spec(_spec)
sys.modules["mine_text_definitions"] = mine  # dataclasses look the module up while it loads
_spec.loader.exec_module(mine)


def _pairs(text):
    return [(short, long) for short, long, _, _ in mine.definitions_in(mine._normal(text))]


@pytest.mark.parametrize("text, expected", [
    ("Data were recorded with intracranial EEG (iEEG) in 12 patients.", [("iEEG", "intracranial EEG")]),
    ("We used functional magnetic resonance imaging (fMRI).", [("fMRI", "functional magnetic resonance imaging")]),
    ("Patients with temporal lobe epilepsy (TLE; n = 20).", [("TLE", "temporal lobe epilepsy")]),
    ("Recorded with iEEG (intracranial EEG) electrodes.", [("iEEG", "intracranial EEG")]),
    ("Patients with Parkinson’s disease (PD).", [("PD", "Parkinson's disease")]),
])
def test_a_definition_gives_its_pair(text, expected) -> None:
    assert _pairs(text) == expected


@pytest.mark.parametrize("text", [
    "Twenty-four adults took part (n = 24).",
    "Results are shown below (see Figure 2).",
    "Licensed under Norms (http://www.opendatacommons.org/norms/odc-by-sa/).",
    "The task lasted ten minutes (600).",
])
def test_no_pair_where_nothing_is_defined(text) -> None:
    assert _pairs(text) == []


def test_also_known_as_gives_its_pair() -> None:
    pairs = [(s, lg, kind) for s, lg, kind, _ in mine.definitions_in("the dorsal stream, also known as where pathway")]
    assert ("dorsal stream", "where pathway", "also_known_as") in pairs


def test_extract_counts_each_dataset_once_with_examples(tmp_path) -> None:
    texts = tmp_path / "texts.jsonl"
    texts.write_text("\n".join([
        "acc|name",  # a psql header line is skipped
        json.dumps({"acc": "ds1", "readme": "field of view (FOV) 220 mm. The field of view (FOV) was ..."}),
        json.dumps({"acc": "ds2", "description": "A field of view (FOV) of 240 mm."}),
    ]), encoding="utf-8")
    [pair] = mine.extract(texts, mine.TEXT_FIELDS)
    assert (pair["short"], pair["long"], pair["n_datasets"]) == ("FOV", "field of view", 2)
    assert [e["acc"] for e in pair["examples"]] == ["ds1", "ds2"]


def _vocabulary(codes=None, written=None, others=None):
    codes, written, others = codes or {}, written or {}, others or {}
    return mine.Vocabulary(codes=lambda t: set(codes.get(t.lower(), ())),
                           written_out=lambda t: written.get(t.lower(), []),
                           other_words=lambda t: others.get(t.lower(), []))


@pytest.mark.parametrize("short, long, vocabulary, status", [
    ("CEST", "chemical exchange saturation transfer",
     _vocabulary(written={"cest": ["chemical exchange saturation transfer"]}), "listed"),
    ("TLE", "temporal lobe epilepsy",
     _vocabulary(codes={"tle": {("diagnosis", "tle")}, "temporal lobe epilepsy": {("diagnosis", "tle")}}), "listed"),
    ("EF", "executive function", _vocabulary(codes={"executive function": {("task", "ef")}}), "code_lacks_short"),
    ("EPI", "echo planar imaging", _vocabulary(codes={"epi": {("suffix", "epi")}}), "code_lacks_long"),
    ("MT", "middle temporal", _vocabulary(codes={"mt": {("suffix", "mtr")}, "middle temporal": {("task", "x")}}),
     "conflict"),
    ("FOV", "field of view", _vocabulary(), "new"),
])
def test_status_against_the_listings(short, long, vocabulary, status) -> None:
    assert mine.status_of({"short": short, "long": long}, vocabulary) == status


def test_filter_leaves_out_listed_and_rare_pairs() -> None:
    pairs = [{"short": "FOV", "long": "field of view", "n_datasets": 3},
             {"short": "XY", "long": "x yonder", "n_datasets": 1},
             {"short": "CEST", "long": "chemical exchange saturation transfer", "n_datasets": 4}]
    vocabulary = _vocabulary(written={"cest": ["chemical exchange saturation transfer"]})
    open_pairs, left_out = mine.filter_pairs(pairs, vocabulary, min_datasets=2)
    assert [p["short"] for p in open_pairs] == ["FOV"]
    assert {p["short"] for p in left_out} == {"XY", "CEST"}


def test_count_flags_show_what_the_search_makes_of_a_word() -> None:
    pair = {"short": "IQ", "long": "intelligence quotient"}
    counts = mine.parse_counts("IQ\t'iq'\t120\nintelligence quotient\t'intellig' <-> 'quotient'\t0\n")
    assert mine.count_flags(pair, counts) == ["short_too_common", "long_found_nowhere"]
    pair = {"short": "3.0 T", "long": "three tesla"}
    counts = mine.parse_counts("3.0 T\t'3.0'\t40\nthree tesla\t'three' <-> 'tesla'\t2\n")
    assert "short_loses_words" in mine.count_flags(pair, counts)


def test_answers_are_parsed_inside_a_code_fence() -> None:
    assert mine.json_list('```json\n[{"id": "a", "keep": true}]\n```') == [{"id": "a", "keep": True}]
    with pytest.raises(mine.ModelCallError):
        mine.json_list("I cannot answer that.")


def test_each_batch_is_asked_once_and_answers_are_kept(tmp_path) -> None:
    pairs = [{"id": str(i), "short": "S", "long": "long s", "kind": "short_form", "n_datasets": 2, "examples": []}
             for i in range(30)]
    calls = []

    def call(system, message):
        ids = [json.loads(line)["id"] for line in message.splitlines()[1:]]
        calls.append(ids)
        return json.dumps([{"id": i, "keep": True} for i in ids])

    answers = mine.ask(pairs, "triage", mine.TRIAGE_SYSTEM, "claude:haiku", tmp_path, call=call)
    assert len(answers) == 30 and [len(c) for c in calls] == [25, 5]
    mine.ask(pairs, "triage", mine.TRIAGE_SYSTEM, "claude:haiku", tmp_path, call=call)
    assert len(calls) == 2  # nothing asked again


@pytest.mark.parametrize("verdicts, decision", [
    ([{"relation": "same"}, {"relation": "same"}], "accept"),
    ([{"relation": "same", "ambiguous": True}, {"relation": "same"}], "disagree"),
    ([{"relation": "same"}, {"relation": "related"}], "disagree"),
    ([{"relation": "wrong"}, {"relation": "related"}], "reject"),
    ([{"relation": "same"}, None], "unjudged"),
])
def test_both_judges_must_say_same(verdicts, decision) -> None:
    assert mine.decide({}, verdicts) == decision


def test_draft_sorts_accepted_pairs_into_their_listings() -> None:
    pairs = [
        {"id": "1", "short": "FOV", "long": "field of view", "kind": "short_form", "status": "new", "codes": []},
        {"id": "2", "short": "EF", "long": "executive function", "kind": "short_form",
         "status": "code_lacks_short", "codes": ["task:ef"]},
        {"id": "3", "short": "IQ", "long": "intelligence quotient", "kind": "short_form", "status": "new",
         "codes": [], "count_flags": ["short_too_common"]},
    ]
    sections = mine.draft(pairs, {"1": "accept", "2": "accept", "3": "accept"})
    assert sections["shorthands.yaml"] == {"FOV": ["field of view"], "IQ": ["intelligence quotient"]}
    # "IQ" matches too many datasets to be added as an other word; the shorthand direction stays.
    assert sections["other_words"] == {"field of view": ["FOV"]}
    assert sections["synonyms to add to a code (type 2, abbreviation)"] == {"task:ef": ["EF"]}


def test_a_long_name_does_not_lose_words_by_its_stop_words() -> None:
    pair = {"short": "NIH", "long": "National Institutes of Health"}
    counts = mine.parse_counts("NIH\t'nih'\t48\nNational Institutes of Health\t"
                               "'nation' <-> 'institut' <2> 'health'\t28\n")
    assert mine.count_flags(pair, counts) == []
