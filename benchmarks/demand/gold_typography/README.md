# Gold answers for questions with accents or unusual characters

Eight questions that are typed correctly but not in plain ASCII: accented
names and places, and characters that come in when text is pasted from a PDF
or typed on a phone. They check that a question and the catalogue text are
normalised the same way (`backend/vocabulary/text_fold.py`; Manning, Raghavan
& Schütze, *Introduction to Information Retrieval*, §2.2). Misspellings are a
different problem and are not in this set.

They are kept apart from `../gold/`, which holds only real requests.

| Id | Question | Catalogue writes | Relevant | Partial |
|---|---|---|---|---|
| ty01 | datasets recorded in Zürich | Zurich, Zürich, Zuerich | 10 | 2 |
| ty02 | datasets recorded in Montréal | Montreal, Montréal, McGill, IUGM, … | 13 | 6 |
| ty03 | datasets from Tübingen | Tuebingen, institute names only | 4 | 0 |
| ty04 | datasets by Meryem Yücel | Yücel, Yucel, "Yücel, Meryem" | 11 | 0 |
| ty05 | datasets by Matti Hämäläinen | Hämäläinen, Hamalainen | 3 | 0 |
| ty06 | substance-naïve adolescents | substance-naivete | 1 | 0 |
| ty07 | EEG data from Alzheimer’s patients (U+2019) | = qf33 | 3 | 5 |
| ty08 | … with resting‐state fMRI (hyphen U+2010) | = qf10 | 4 | 2 |

Some of them are expected to fail still: "Tübingen" folds to `tubingen`, the
catalogue writes `tuebingen` (the German ue spelling is not an equivalence yet),
and "naïve" does not share a stem with "naivete". ty02 has false friends: the
two datasets that write "Montréal" only name a device made there.

## Files

| File | What |
|---|---|
| `judgments.yaml` | Per question: what counts, and every relevant, partial and unsure dataset with a one-line reason |
| `questions.yaml` | The questions, in the format `../record_run.py` and `../replay_run.py` read (`--queries`, `--prefix ty`) |
| `requests_truth.json` | The answers in the format of `../gold/requests_truth.json`; every other catalogue dataset is `not_relevant` |

## How the answers were decided

On a copy of the production catalogue (2026-11-30), candidates came from every
spelling of the name in the dataset names, descriptions, READMEs, scanner
institutions and author lists. Claude read each candidate's matching
passages and institutions and decided by the `relevant_if` of the question.
ty07 and ty08 copy the reviewed answers of qf33 and qf10 (snapshot
2026-11-14). A person has not reviewed these labels yet.

## Running

`recording_2026-11-30.json` holds the models' answers to the eight questions
(Gemini 2.5 Flash, 10 calls, about $0.03), recorded with text-kinds 6be9598.
`../replay_run.py --recording gold_typography/recording_2026-11-30.json
--queries gold_typography/questions.yaml --prefix ty` repeats them without
model calls; a change to a prompt needs a new recording (`../record_run.py`,
same arguments). Score with

```bash
: > /tmp/none.txt
python3 benchmarks/recall/eval_recall.py score <run.json> \
  --truth benchmarks/demand/gold_typography/requests_truth.json --held-out-file /tmp/none.txt
```

## First result (2026-11-30)

Replay of the recording on a copy of the production catalogue, before
(382b0f0, vectors with accents, migration 0005) and after (6be9598, vectors
without accents, 0006):

| Id | Recall | Precision before → after | Missed |
|---|---|---|---|
| ty01 Zürich | 90% | 69% → 69% | ds003830 (only the scanner header says Tierspital_Zuerich) |
| ty02 Montréal | 69% | 22% → 21% | ds004507, ds005616, ds006756, ds007067 |
| ty03 Tübingen | 75% | 23% → 23% | ds005903 (Hertie-Institut) |
| ty04 Yücel | 100% | 100% → 100% | |
| ty05 Hämäläinen | 67% | 100% → 100% | ds004107 ("M.S. Hamalainen": initials, not the accent) |
| ty06 substance-naïve | 100% | 1% → 1% | found, but ranked below 20 of 136 adolescent datasets |
| ty07 Alzheimer’s | 100% | 38% → 38% | |
| ty08 resting‐state | 100% | 27% → 27% | |

The only change: ty02 also returns ds004129 and ds004131, which write
"Montréal" only for a device maker, so precision drops by them. Places and
authors were already found before, because they are matched through the
institution, site and author fields, which fold names on their own (ü = ue
included). On this catalogue the unaccented vectors matter little: accents
are rare outside names.
