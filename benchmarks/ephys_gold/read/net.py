#!/usr/bin/env python3
"""Keyword net: a second way into the judges' pile, next to the first reader.

    python3 net.py    # writes net_pairs.jsonl

The first reader's misses are never read again, so for each question whose
topic a few words mark, every card whose text (name, description, README,
papers, file names) matches is sent to the judges as well. The patterns were
written from the criteria, before any judge label was seen, and do not come
from any search engine. Questions without a pattern rely on the first reader.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# question -> (text pattern, recording types the dataset must have; empty = any)
NETS = {
    "e01": (r"psychos|schizophren|schizoaffective|bipolar disorder", {"meg"}),
    "e02": (r"ecog|electrocorticog|benchmark|train(ing)?[ /-]?(and )?test", {"ieeg"}),
    "e05": (r"interictal|spike|pre-?ictal|epilep", {"meg", "ieeg"}),
    "e06": (r"neuromag|elekta|megin|vectorview|triux|chpi|crosstalk|fine.?calibration", {"meg"}),
    "e07": (r"\b(tell(ing)?|told) (a )?lies?\b|\blie detection|\blied\b|decepti|deceiv|guilty knowledge|concealed information", set()),
    "e08": (r"epilep|seizure", {"mri"}),
    "e09": (r"sleep|polysomno|\bN2\b|\bREM\b", set()),
    "e10": (r"neonat|newborn|preterm|infant", set()),
    "e11": (r"epilep|seizure|temporal lobe|\bTLE\b", {"meg"}),
    "e12": (r"epilep|seizure", set()),
    "e13": (r"(simultaneous|concurrent)\w*[^.]{0,80}(fmri|mri|bold)|(fmri|mri|bold)[^.]{0,80}(simultaneous|concurrent)|eeg-fmri|eeg/fmri|fmri-eeg|inside the scanner|mr-compatible|gradient artifact", set()),
    "e16": (r"an(a)?esthe|propofol|sevoflurane|sedation|ketamine|xenon|dexmedetomidine", set()),
    "e17": (r"\bTMS\b|transcranial|tDCS|tACS|magnetic stimulation|direct current stimulation", set()),
    "e18": (r"ssvep|steady.?state visual|flicker|frequency.?tagg", set()),
    "e19": (r"seizure|ictal|epilep", set()),
    "e20": (r"addict|alcohol|nicotine|smok|cocaine|cannabis|opioid|substance|gambling|craving", set()),
    "e21": (r"epilep|temporal lobe|\bTLE\b", set()),
    "e22": (r"motor.?imager|imagined movement|kinesthetic imagery", set()),
    "e23": (r"eye.?track|eyelink|tobii|gaze|pupil", set()),
    "e25": (r"quadripleg|tetrapleg|spinal cord injur|paralys|\bALS\b|locked.?in", set()),
    "e30": (r"motor.?imager|imagined movement|kinesthetic imagery", set()),
    "e31": (r"parkinson", set()),
    "e32": (r"\bdriving\b|\bdrivers?\b|vehicle|steering|car simulat", set()),
    "e33": (r"natural(istic)? speech|story|stories|narrat|audiobook|podcast|listening", set()),
    "e34": (r"rsvp|rapid serial|word.by.word|reading", set()),
    "e36": (r"seizure|ictal|epilep", {"eeg"}),
    "e37": (r"imagined speech|covert speech|inner speech|speech imagery|silent speech", set()),
    "e38": (r"epilep|seizure|interictal", {"ieeg"}),
    "e39": (r"sleep|\bREM\b|\bN2\b|\bN3\b", {"ieeg"}),
    "e40": (r"epilep|seizure|drug.?resistant|refractory", {"ieeg"}),
    "e41": (r"rest", {"meg"}),
    "e42": (r"emotion|valence|arousal|affective", set()),
    "e44": (r"p300 speller|speller|row.?column|6 ?x ?6|6 ?× ?6", set()),
}
DATATYPE = {"eeg": "electroencephalography", "meg": "magnetoencephalography", "ieeg": "intracranial_eeg",
            "mri": "anatomical_mri"}


def main() -> None:
    cards = [json.loads(line) for line in (HERE / "cards_judge.jsonl").open()]
    flagged = {(q, r["acc"]) for r in map(json.loads, (HERE / "flagged_sonnet.jsonl").open()) for q in r["flagged"]}
    pairs = []
    for qid, (pattern, needs) in NETS.items():
        regex = re.compile(pattern, re.I)
        for card in cards:
            have = set(card.get("recorded", {}).get("datatypes") or [])
            if needs and not any(DATATYPE[n] in have for n in needs):
                continue
            text = json.dumps({k: card.get(k) for k in ("name", "description", "readme", "primary_papers")},
                              ensure_ascii=False)
            files = card.get("files_checked_on_openneuro", {})
            text += " " + " ".join(files.get("first_subject_file_patterns", []) + files.get("root_files", []))
            if regex.search(text) and (qid, card["acc"]) not in flagged:
                pairs.append({"query": qid, "acc": card["acc"]})
    with (HERE / "net_pairs.jsonl").open("w") as out:
        for pair in pairs:
            out.write(json.dumps(pair) + "\n")
    counts = {}
    for pair in pairs:
        counts[pair["query"]] = counts.get(pair["query"], 0) + 1
    print(f"{len(pairs)} pairs not flagged by the first reader:", counts)


if __name__ == "__main__":
    main()
