# Vocabulary lookup test set

Does a term land on the right codes? The planner turns a question into terms
("schizophrenia", "fMRI", "flanker task"); the vocabulary lookup
(`backend/vocabulary/lookup/retriever.py`) turns each term into codes the database stores.
A wrong code finds the wrong datasets; a missing code loses right ones. This set
tests that step alone: no model, no database, about ten seconds.

## Files

| file | what |
|---|---|
| `terms.jsonl` | 503 terms with their expected codes: 138 diagnosis, 365 scan |
| `JUDGING.md` | the rules the expected codes follow (`must`, `may`, `must_not`) |
| `test_bench_vocabulary.py` | the benchmark run, plus tests of the scoring |
| `vocab_lookup.py` | looks a term up the way a search does |
| `vocab_score.py` | scores one term |
| `build_candidates.py` | collects the terms and the codes to judge → `candidates.json` |
| `build_gold.py` | checks the judges' files and writes `terms.jsonl` |
| `planner_terms.json` | the planner's terms in recorded runs of the real requests and easy searches |

## Where the terms come from

- **planner** (213): what the planner really produced in recorded runs.
- **known_error** (5): the mistakes listed in HANDOFF.md ("type 2 diabetes" → type 1,
  "pain" → fibromyalgia, "palsy" → Parkinson's, "task-based", "CT").
- **old_gold** (363): the terms of `../ground_truth/rag_terms*.jsonl`. That file's
  answers were written by a model in April and some are wrong ("PET" → perfusion ASL);
  only its terms were kept. `../eval_rag.py` no longer runs (it imports `RAG/`).

A term is looked up as the search does it (`preprocess.resolve.rag.build_rag_requests`, then the
retriever): a diagnosis term as a group's diagnosis, a scan term as a scan requirement,
which looks in datatype, suffix and task at once. Words the search drops before the
lookup ("patients", "healthy controls") return nothing, and that is expected. Left out:
the database check that drops codes no dataset has.

## Running

```
python -m pytest benchmarks/vocabulary --bench            # dev split (298 terms)
python -m pytest benchmarks/vocabulary --bench --record   # and log the run
```

A case is right when every `must` code comes back and no `must_not` code does. Its score
is the share of `must` codes found, lowered by each `must_not` code returned. The test
fails when a term scores lower than in the last logged run.

## First results (2026-11-30, all 503 terms)

| | terms | all right | `must` codes found | terms with a wrong code |
|---|---|---|---|---|
| diagnosis | 138 | 79% | 90% | 9% |
| scan | 365 | 43% | 66% | 24% |

What the judges found most often:

- **Variants are not linked.** "rest" finds resting state but not its eyes-open and
  eyes-closed variants: they have no `broader` link to it. The same for go/no-go,
  flanker, n-back, oddball, retinotopy and movie variants.
- **Scan words go to the wrong column.** "MRS", "MoCap", "M/EEG", "diffusion data" miss
  their suffix or datatype codes; general words ("task", "task-based") pick up tasks.
- **Shared words pick related but different codes.** "type 2 diabetes" → type 1, "pain"
  → fibromyalgia, "palsy" → Parkinson's, "focal epilepsy" → West syndrome, "MID" →
  motion-in-depth tasks.

## Status

The expected codes were drafted by Claude (four judges, same rules, spot-checked).
**No person has reviewed them yet.** A failing case can be a wrong expectation as well as
a wrong lookup; the judges' least certain cases are listed in the PR description.
