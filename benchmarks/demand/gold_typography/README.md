# Gold answers for questions with accents or unusual characters

Eight questions that are typed correctly but not in plain ASCII: accented
names and places, and characters that come in when text is pasted from a PDF
or typed on a phone. They check that a question and the catalogue text are
normalised the same way (`backend/vocabulary/text_search/text_fold.py`; Manning, Raghavan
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

The questions are new, so they need one recorded run with the models
(`../record_run.py --queries gold_typography/questions.yaml --prefix ty`);
after that, `../replay_run.py` repeats them without model calls. Score with

```bash
: > /tmp/none.txt
python3 benchmarks/recall/eval_recall.py score <run.json> \
  --truth benchmarks/demand/gold_typography/requests_truth.json --held-out-file /tmp/none.txt
```
