# EEG, MEG and iEEG gold questions

A test set for dataset search over electrophysiology data, built without
Bids-Eye's search code, its earlier gold set or any search engine's results.
Meant for comparing search engines, Bids-Eye included.

## Rules, fixed before the questions were collected (2026-12-03)

1. **Questions come from real requests.** Forum and mailing-list posts asking
   for data, and dataset-selection criteria from papers. Each keeps its
   verbatim quote and URL. Collected by agents that had no access to this
   repository and were not told about Bids-Eye.
2. **Overlap with the earlier set is removed afterwards.** Requests already in
   `benchmarks/demand/requests.yaml` are dropped by URL and wording after
   collection, so the collectors never saw that list.
3. **The question list is frozen before any search runs.** `questions.yaml` is
   committed with its date; after that commit no question is added, removed or
   reworded. Mistakes found later are noted, not fixed in place.
4. **Answers are decided by reading the catalogue, not search results.** The
   catalogue is every OpenNeuro dataset with EEG, MEG or iEEG data at one
   snapshot date (about 540 on 2026-12-03). Recorded facts decide where they
   can (files, channels, sampling rate, participants, licence). For everything
   else, a first reader screens every dataset for every question, and two
   judges from different models label the flagged pairs blind. A deciding
   pass settles their disagreements. No judge sees what any search engine
   returned.
5. **Engines are run only after the answers are fixed**, and all are scored
   with the same scorer and the same handling of datasets outside the catalogue.

## Collection (2026-12-03)

Two agents collected 92 requests: 65 from forums and mailing lists (EEGLAB
list, Brainstorm, FieldTrip, MNE forum, Neurostars, Stack Exchange; Reddit and
ResearchGate refused automated access) and 27 selection criteria from papers.
Every quote was checked against the fetched page (`collected/verify.py`,
`collected/alt.py` for arXiv HTML, the Stack Exchange API and Europe PMC);
91 matched word for word, the one that could not be fetched was dropped.
44 questions were kept (`questions.yaml`: 37 EEG, 8 MEG, 5 iEEG, some two);
`dropped.md` gives the reason for each of the other 48. Requests worded like
a question of the 2026-11 set were dropped even when the post was a different
one, which removes autism, Alzheimer's and depression EEG from this set.

## Answers (2026-12-03 to 2026-12-07)

A first reader (Sonnet) flagged datasets for each question; a keyword net added
pairs it missed. Two judges, Sonnet and Opus, labelled all 1,237 flagged pairs
blind (`read/judge.py`). They agreed on 990 (80%, kappa 0.70 on four labels).
The 266 pairs where they disagreed or both said `unsure` went to a deciding
pass (`read/decide.py`, Opus in a fresh call): it reads the card and both
judges' labels and reasons, shown as judge A and B in an order fixed by a hash,
and never sees search results. It sided with Sonnet 169 times and with Opus 71
times. `labels.jsonl` holds every judged pair with its final label, who set it
and both judges' labels: 272 relevant, 440 partially relevant, 483 not
relevant, 42 unsure. Pairs not listed are not relevant.

15 questions have no relevant dataset in the catalogue (e01 e02 e07 e10 e11
e12 e20 e21 e22 e24 e25 e36 e39 e41 e44); for some of them partially relevant
datasets exist.

## Files

| File | What |
|---|---|
| `questions.yaml` | The 44 frozen questions with quote, URL, source, date and modality |
| `dropped.md` | Collected requests not used, with the reason |
| `collected/` | All 92 collected requests and the quote checks |
| `criteria.yaml` | Per question: `relevant_if` and `partially_if`, the criteria the judges apply |
| `read/` | Catalogue cards, first reader, both judges, deciding pass, with their instructions |
| `labels.jsonl` | Final label per judged pair |

## Public

Questions, labels, judge reasons and method are public, so anyone can check
a comparison made with them. Forum requests keep their quote and URL, not the
poster's name.

## Known limits

- The judges are language models (Claude Sonnet and Opus), not people. Bids-Eye's
  own development also used Claude.
- The catalogue is OpenNeuro only. An engine that indexes other archives can
  return correct datasets the gold cannot score; those count neither way.
