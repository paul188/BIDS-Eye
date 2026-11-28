# Building the term table: state (2026-11-22)

Done: both tables built and scored; see README.md "Building the table". The Cognitive Atlas download stopped at 743 of 858 tasks (not needed for the model table).

## Earlier state (2026-11-22 ~01:15 UTC)

Paul asked to build the table from Cognitive Atlas and the papers, then score it.
Inputs and outputs live in `~/.cache/bidseye_synonyms/` (not in the repo).

| Step | Script | State |
|---|---|---|
| 1. Cognitive Atlas download | `fetch_cognitive_atlas.py` | 743 of 858 tasks, 0 of 918 concepts. Resumes. |
| 2. Paper terms, lists, co-occurrence | `papers_extract.py` | done: `papers.json` (55,755 terms, 21,355 list pairs) |
| 3. Table | `build_table.py` | test build on partial Atlas data: `table_partial.json` |
| 4. Quick score (terms alone) | `score_table.py` | works |
| 5. Rerun gold SQL with terms added | `rerun.py` | works; partial result in `rerun_partial.json` |

## Resume

```bash
cd ~/.cache/bidseye_synonyms/ca && python3 ~/Desktop/Bids-Eye/benchmarks/synonyms/fetch_cognitive_atlas.py   # ~10 min
cd ~/Desktop/Bids-Eye/benchmarks/synonyms
export PYTHONPATH=~/.cache/bidseye_grammar/nlplib
C=~/.cache/bidseye_synonyms
python3 build_table.py $C/ca $C/papers.json $C/table.json        # ~4 min, counts terms on production (read-only)
python3 rerun.py $C/table.json $C/rerun.json                      # ~30 s, read-only
python3 score_table.py $C/table.json $C/score.json                # optional
```

`papers.json` can be rebuilt with
`python3 papers_extract.py ~/.cache/bidseye_grammar/papers.parsed.jsonl.gz $C/papers.json` (~3 min).

## Partial result (half the Atlas tasks, no concepts)

Rerunning the 36 text-judged gold requests' own SQL with the terms ORed into
each text search (baseline reproduces every stored count):

| variant | recall | precision (relevant or partial) |
|---|---|---|
| baseline | 65.8% | 74.7% |
| Atlas + lists named in >= 2 papers | 69.1% | 69.3% |
| + single-paper lists | 71.4% | 53.4% |
| + co-occurrence | 72.7% | 48.4% |

Lookup uses the phrases the run searched (as production would for the model's
text search), longest key first; keys used by more than 200 datasets (one word)
or 400 (several words) are skipped. Terms more than 90 datasets use are dropped.

## Next step: alternatives in the pipeline (2026-11-23)

Paul: "yes please do" (prepare the prompt change and run the gold benchmark).
Worktree `../Bids-Eye-alternatives`, branch `concept-alternatives` on ebc6c0a,
changes NOT committed (run script ships the folder): QueryPlan.scan_term_alternatives
(prompt 1.3.3), description alternatives may name instances (2.1), both checked by
topics._checked_alternatives, searched as text_match(..., 'also') next to a scan
term's text fallback / loose search; description alternatives back to 'also'
(regression from the 11-17 merge: they were 'near', so "go last" never fired).
Tests: 1457 passed; ruff, mypy clean.

Runs (benchmarks/synonyms/run_gold_on_server.sh, not in the repo: it mounts the old RAG/ and LLM_preprocessor/ folders): basea/baseb = main
ebc6c0a, canda/candb = the worktree. Results land in benchmarks/synonyms/results/.
Score: python3 benchmarks/recall/eval_recall.py score <run.json> \
  --truth benchmarks/demand/gold/requests_truth.json --held-out-file /tmp/none.txt
