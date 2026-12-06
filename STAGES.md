# Stages

Each module belongs to one stage. A stage hands the next one a typed object
and reads nothing else from it, so one stage can change without touching the
others. `lint-imports` (run from `backend/`, rules in `backend/pyproject.toml`)
checks the order in CI.

## Search (per question)

| Stage | Takes | Passes on | Code |
|---|---|---|---|
| understand | the question | `CheckedPlan` (`preprocess/plan.py`) | `llm/preprocess`: initial_plan, plan, query_string_processing, topics, describing, wording |
| resolve | `CheckedPlan` | `AugmentedQueryPlan` (`preprocess/plan.py`), `ScoredFilter` (`contracts/resolve.py`) | `llm/preprocess`: pipeline, rag, augment, related, catalogue, fields; `vocabulary/retriever.py` |
| compile | `AugmentedQueryPlan` | `TextToSQLResult` (`contracts/translation.py`) | `services/translate`, `services/uncertain` |
| retrieve | `TextToSQLResult` | `OpenSearch` (`services/stores/open_searches.py`) | `services/search`, `services/stores`, `services/query_guard.py` |
| rank, rerank | `OpenSearch` | ordered rows, `RerankResult` (`services/results/rerank.py`) | `services/results/rankers.py`, `services/results/rerank.py`, `services/evidence` |
| present | rows | `QueryResponse`, `DatasetSchema` (`contracts/results.py`) | `services/results/display`, `routers` |

Underneath every stage, imported by any of them: `contracts/`,
`services/schema`, `services/sources`, `services/fulltext`,
`services/database_stats`, `services/sql_tree.py`, `services/asked.py`,
`services/switches.py`, `vocabulary/`, `config/`.

Rules (`backend/pyproject.toml`, `[tool.importlinter]`):

- `services/` never imports `routers/`. A model a service builds goes into `contracts/`.
- `contracts/` imports no stage.
- In the order routers → search → stores → results → translate → preprocess →
  uncertain → evidence → contracts, a package imports only packages after it.

## Data (offline, after each crawl)

Not checked yet. The steps and their order are in `ingest/openneuro-crawler/post_crawl.py`.

| Stage | Code |
|---|---|
| fetch | `ingest/openneuro-crawler` (crawler_service, remote/openneuro, remote/graphql), `BIDS-SQL/input_pipeline.py` |
| normalize | `BIDS-SQL` (rules, participant_columns), `remote/` (file_codes, participant_codes, participant_groups), `services/schema` (sidecar_values, subject_recordings) |
| enrich | `remote/` (paper_*, dataset_links, site_places), `ingest/backfill`, `services/indexing` |
| index | `remote/dataset_facets`, `services/schema/precomputed.py`, `services/fulltext/vectors.py`, `services/indexing/text_embeddings.py`, `vocabulary` indexes |

## Open

- `services/translate/sql_rewriter.py` imports `services/results/rankers.py`:
  `build_page_sql` adds the ranking to the base SQL. It belongs to rank.
- `services/stores/saved_sql.py` imports `services/search/search_runner.py` for `MIN_RESULTS`.
- `ScoredFilter` is defined twice: `contracts/resolve.py` and `preprocess/plan.py`.
- Rerank hands its order to the page query by setting fields of `OpenSearch`
  (`rerank_ordered`, `rerank_demoted`, `rerank_hidden`), not as a result of its own.
- `contracts/translation.py` imports `RankQuery` from `services/fulltext/ranking.py`.
