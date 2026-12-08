# How much the SQL examples matter

When the plan compiler cannot build a search's SQL itself, the SQL model
writes it (`backend/services/translate/text_to_sql.py`). Its prompt then holds
five example questions with their correct SQL, picked from
`backend/services/translate/prompt/few_shot_examples.json`. This benchmark
asks: how much better does the SQL get with better examples, and how much
worse with poor ones or none?

It uses the demand gold (`../gold/`): the requests of the 70 whose plans
the compiler declines. For each one the plan stays fixed (taken from a
recording), and only the examples change.

## The levels

From a perfect example down to none (`example_ladder.py`):

| level | what the SQL model sees |
|---|---|
| reference | no model call: the reference SQL itself. The best score possible, and the check that the reference SQL is right |
| exact | the request itself with its reference SQL, then today's picks |
| same_shape | a hand-written request with the same SQL shape and other values (another threshold, another modality), then today's picks |
| partial | a hand-written request that shares only part of the shape, then today's picks |
| production | today's picks: what the live search shows |
| unrelated | today's picker, choosing only from families the plan does not ask for |
| none | no examples |

The hand-written examples come first and today's picks fill up to five,
so the levels differ in how good the best example is, not in how many
examples there are. The hand-written parts are in `ladder.yaml`: per request a
reference SQL (where the gold is a rule on recorded facts, the SQL follows
that rule), one same-shape and one partial example. Every SQL there passes
the static query guard (tested) and runs on the catalogue.

## Files

- `ladder.yaml`: the requests, reference SQL and hand-written examples
- `example_ladder.py`: which examples each level shows; used by both the
  server run and the test, so they cannot disagree
- `recordings/`: the plans every run replays (one file per recording; its
  hash is the `plans` switch of the logged runs)
- `raw/`: the run files as the server wrote them, gzipped (returned
  datasets, final SQL, the model's SQL, the examples shown, token counts)
- `test_bench_sql_examples.py`: scores a run file and logs it as component
  `demand.sql_examples`; switches `examples` (the level) and `plans`
- `report.py`: the levels side by side, rebuilt from `benchmarks/runs/`

The logged runs (`benchmarks/runs/runs.jsonl`, `items/`) keep the scores per
request, the model's SQL and the examples it saw. With `raw/` and
`recordings/` everything is in git: nothing depends on the server's
scratch folder.

## Running it

On the server, in a one-off backend container next to the live one (the
searches are read-only; levels other than reference call the SQL model):

    # 1. plans, once per study: a normal recording of the ladder's requests
    python benchmarks/demand/record_run.py --backend-dir /app/backend \
        --prefix <ids of ladder.yaml, comma-separated> \
        --out record.json --recording plans.json
    # 2. one run per level (and repeat)
    python benchmarks/demand/replay_run.py --backend-dir /app/backend \
        --recording benchmarks/demand/sql_examples/recordings/<plans>.json \
        --sql live --examples exact --out exact_1.json

In this mode the SQL is not repaired by a second model call when the
database rejects it: the run measures the SQL as the examples made it.

Back here, gzip each run file into `raw/<plans date>_<level>_<n>.json.gz`, then

    python -m pytest benchmarks/demand/sql_examples --bench --record \
        --demand-run benchmarks/demand/sql_examples/raw/<file>.json.gz
    python benchmarks/demand/sql_examples/report.py

and commit `raw/`, `benchmarks/runs/runs.jsonl` and `benchmarks/runs/items/`
together. A repeat of a level is compared with its previous run, so the
test prints how much the model varies between two identical runs; it fails
when a request scores lower than before, but the run is logged first.

Only requests the SQL model wrote count in the metrics (`model_written`).
The others stay as cases marked `sql_path: compiled`.

## Limits

- Few requests: the compiler takes most of the 70. The result says how
  much the examples matter for the hard remainder, not for typical searches.
- One recording of plans. A new plan model or prompt changes which requests
  reach the SQL model; record new plans and start a new `plans` series.
- The rewriter adds the plan's own text conditions to whatever SQL is
  written (`text_match` from the plan's description terms). Where those
  are too strict, no SQL can find the answer: then even reference scores low.
- The reference SQL is one person's reading of the request. For judged
  requests (qf07, qf21, qf40) it cannot express everything the judges read.

## Results

### 2026-12-02: plans e5d35a5b8e9e, code 642efce, gemini-2.5-flash

12 requests in the ladder; with these plans the compiler took 5 (qf05,
qf27, qf32, qp14, qx09), so 7 reached the SQL model. Each level ran twice:
the two runs gave the same result for every request (temperature 0 with a
seed), so the differences below are not noise. About 160 SQL calls of ~6.5k
input tokens each.

| level | recall | precision | F1 | all found |
|---|---|---|---|---|
| reference (no model) | 0.98 | 0.84 | 0.87 | 5 of 7 |
| exact | 0.73 | 0.94 | 0.71 | 4 of 7 |
| same_shape | 0.72 | 0.88 | 0.70 | 4 of 7 |
| partial | 0.59 | 0.77 | 0.58 | 3 of 7 |
| production | 0.58 | 0.82 | 0.59 | 3 of 7 |
| unrelated | 0.74 | 0.86 | 0.73 | 4 of 7 |
| none | 0.73 | 0.94 | 0.71 | 4 of 7 |

F1 per request (identical in both runs):

| request | reference | exact | same_shape | partial | production | unrelated | none |
|---|---|---|---|---|---|---|---|
| qf07 decoding, block design, sessions | 0.32 | 0.20 | 0.05 | 0.24 | 0.20 | 0.20 | 0.20 |
| qf21 low field paired with 3 T | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| qf34 MRI, public domain | 1.00 | 0.99 | 0.99 | 0.99 | 0.97 | 0.99 | 0.99 |
| qf40 MRI and CT, same subjects | 0.86 | 0.86 | 0.86 | 0.86 | 0.00 | 0.86 | 0.86 |
| qp01 T1w and BOLD per subject | 0.98 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 |
| qp05 rest, T1w same session, TR | 0.98 | 0.00 | 0.02 | 0.00 | 0.00 | 0.11 | 0.00 |
| qx11 file name | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

What it shows:

- **Good examples add nothing measurable.** Even the request itself with
  its correct SQL (exact) scores the same as no examples (0.73 / 0.73).
  The model does read the examples: at level exact its SQL is close to the
  reference for qf21, qf34, qf40 and qp01 (text similarity 0.83 to 1.00,
  against 0.48 to 0.63 for its SQL at level none). But it found the same
  datasets for those without the example. Where the example and the
  augmented question's "Resolved DB filters, copy verbatim" block disagree,
  the block wins (as the system prompt tells it to): for qp05 the plan
  resolved "EPI" to `epi_field_map` (a field map, not a BOLD run), and the
  exact-level SQL keeps the field maps although the example shows
  `fmri_bold` (similarity 0.26); for qf07 it keeps the plan's task codes
  and block-design condition (0.20). The gap to the ceiling (0.98) comes
  from the plan, not from how the examples are shown.
- **Poor examples can cost a whole request.** With today's picks qf40 got
  SQL with a missing parenthesis (the picks were licence examples, "CCO
  license"); with the partial example qf21 got a per-subject shape that
  hit the statement timeout. In live use the repair call might save these;
  here both fell back to the 200-dataset sample. Today's picker scores
  lowest of all levels (0.58), below no examples (0.73) and below examples
  from unrelated families (0.74).
- Seven requests and one plan recording: a direction, not a measurement
  to tune weights on.

Side finding (not part of this benchmark): when recording the plans, the
live SQL repair for qf40 turned `{{COLS}}` into `STRUCT(STRUCT(COLS))`, so
the corrected SQL failed too and the search fell back to the sample.

### 2026-12-08: FILTER_REFS off vs on (code d841e3fd, gemini-2.5-flash)

Does the SQL model do better when it names the filter lines
(`filter_line('F2')`) instead of copying their SQL? Level `none`, plans
e5d35a5b8e9e replayed with `--rerun-pipeline`: the planner's recorded answer
is kept, and the lookup and filter lines are rebuilt by today's code. The
2026-12-02 recordings no longer load as whole plans (`resolved` changed
from a list to a mapping). So these runs do not compare one to one with the
2026-12-02 table. With today's code the compiler takes 7 of the 12 requests,
so 5 reached the SQL model. Each setting ran twice, and the repeats were
identical. Files: `raw/2026-12-08_none_{1,2}.json.gz` (off) and
`raw/2026-12-08_filter_refs_{1,2}.json.gz` (on).

| setting | recall | precision | F1 | all found |
|---|---|---|---|---|
| off (copy SQL) | 0.72 | 0.85 | 0.70 | 2 of 5 |
| on (name lines) | 0.89 | 0.89 | 0.88 | 3 of 5 |

| request | F1 off | F1 on |
|---|---|---|
| qf21 low field paired with 3 T | 0.00 | 1.00 |
| qf34 MRI, public domain | 0.99 | 0.99 |
| qf40 MRI and CT, same subjects | 0.86 | 0.86 |
| qp01 T1w and BOLD per subject | 0.95 | 0.97 |
| qp05 rest, T1w same session, TR | 0.68 | 0.56 |

What it shows:

- **qf21 gained, but not from a fixed copy.** Both settings wrote a
  per-subject query by hand. With names, the model used the line F1 and
  dropped the "same session" condition. That reading finds all 8 expected
  datasets; the other finds none.
- **qp05 lost.** The request needs a per-subject shape, and with names the
  model used no line at all. It wrote every condition itself from the codes
  listed after the scan lines, and left out the rest line's text fallback
  (`OR text_match('resting-state')`). The copying setting kept that fallback.
- Five requests are too few to decide. The next change to try: tell the
  model to keep using every line by name and to add the per-subject
  conditions next to them, not in their place.
