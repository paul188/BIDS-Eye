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

See `report.py`; the table of the first study is below.
