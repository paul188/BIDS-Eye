#!/usr/bin/env python3
"""Export the catalogue and one card per dataset for the readers.

    python make_cards.py <main checkout of Bids-Eye>

Cards come from the 2026-11 gold set's fact dumps (snapshot 2026-11-14,
1,718 OpenNeuro datasets), through its card builder
(benchmarks/demand/gold/full_read/flag_all.py: dataset_card). The fact dumps
live in that checkout's git-ignored work folder, so this runs there once and
leaves cards.jsonl here; everything after reads only this folder.

Catalogue: every dataset with EEG, MEG or iEEG files, plus every dataset
whose name, description or README names one of those recordings (data kept
in sourcedata or next to fMRI).
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL_READ = Path(sys.argv[1]) / "benchmarks" / "demand" / "gold" / "full_read"
sys.path.insert(0, str(FULL_READ))
sys.argv = sys.argv[:1]
import flag_all  # noqa: E402

DATATYPES = {"electroencephalography", "magnetoencephalography", "intracranial_eeg"}
MENTION = re.compile(r"\b(EEG|MEG|iEEG|ECoG|sEEG|electroencephalog\w*|magnetoencephalog\w*|"
                     r"electrocorticog\w*|stereo-?EEG)\b", re.I)

_, cards, _ = flag_all.load_pipeline()
datasets = cards.D
by_datatype = sorted(a for a, d in datasets.items() if DATATYPES & set(d.get("all_datatypes") or []))
by_text = sorted(a for a, d in datasets.items() if a not in by_datatype and MENTION.search(
    " ".join(str(d.get(k) or "") for k in ("name", "description", "readme"))))
json.dump({"snapshot": "2026-11-14", "by_datatype": by_datatype, "by_text_mention": by_text},
          (HERE / "catalogue.json").open("w"), indent=1)
with (HERE / "cards.jsonl").open("w") as out:
    for acc in by_datatype + by_text:
        out.write(flag_all.dataset_card(cards, datasets, acc) + "\n")
print(f"{len(by_datatype)} by datatype, {len(by_text)} by mention")
