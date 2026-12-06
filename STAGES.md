# Stages

Each module belongs to one stage. A stage hands the next one a typed object
and reads nothing else from it, so one stage can change without touching the
others. `lint-imports` (run from `backend/`, rules in `backend/pyproject.toml`)
checks the order in CI.

## Search (per question)

| Stage | Takes | Passes on | Code |
|---|---|---|---|
| understand | the question | `CheckedPlan` (`preprocess/plan.py`) | `llm/preprocess`: initial_plan, prompt, query_string_processing, wording, describing, topics |
| resolve | `CheckedPlan` | `AugmentedQueryPlan` (`preprocess/plan.py`), `ScoredFilter` (`contracts/resolve.py`) | `llm/preprocess`: rag, augment, related, cohorts, sql_writer, topic_lookup, fields; `vocabulary/retriever.py` |
| compile | `AugmentedQueryPlan` | `TextToSQLResult` (`contracts/translation.py`), with its `RankQuery` (`contracts/rank_query.py`) | `search_pipeline/compile`, with `services/uncertain` (also read by present) |
| retrieve | `TextToSQLResult` | `OpenSearch` (`services/stores/open_searches.py`) | `search_pipeline/retrieve`, with `services/stores` (also read by `routers`) and `services/query_guard.py` (also used by compile) |
| rank, rerank | `OpenSearch` | `RerankOrder` (`contracts/rerank.py`), kept in `OpenSearch.rerank` | `search_pipeline/rank` (rankers, page_sql), `search_pipeline/rerank/rerank.py`, `services/evidence` |
| present | rows | `QueryResponse`, `DatasetSchema` (`contracts/results.py`) | `search_pipeline/present`, `routers` |

Underneath every stage, imported by any of them: `contracts/`,
`services/schema`, `services/sources`, `services/fulltext`,
`services/database_stats`, `services/sql_tree.py`, `services/asked.py`,
`services/switches.py`, `vocabulary/`, `config/`.

Rules (`backend/pyproject.toml`, `[tool.importlinter]`):

- `services/` and `search_pipeline/` never import `routers/`. A model a service builds goes into `contracts/`.
- `contracts/` imports nothing of `services/`, `routers/` or `preprocess/`.
- In the order routers → retrieve → stores → present → rerank → rank → compile →
  preprocess → uncertain → evidence → contracts, a package imports only packages after it.
- Inside `llm/preprocess`: pipeline.py runs both stages; resolve's modules may
  import understand's, never the reverse; both read plan.py, filters.py,
  settings.py and service_layer_imports.py.

Stage folders: each stage moves to `backend/search_pipeline/<stage>/`, its
tests to `backend/tests/search_pipeline/<stage>/`, one stage per PR. Moved:
present, rerank, rank, retrieve, compile. understand and resolve stay in
`llm/preprocess`, which is installed on its own and runs without the backend;
they move to `preprocess/understand/` and `preprocess/resolve/` inside it.

## Data (offline, after each crawl)

Not checked yet. The steps and their order are in `ingest/openneuro-crawler/post_crawl.py`.

| Stage | Code |
|---|---|
| fetch | `ingest/openneuro-crawler` (crawler_service, remote/openneuro, remote/graphql), `BIDS-SQL/input_pipeline.py` |
| normalize | `BIDS-SQL` (rules, participant_columns), `remote/` (file_codes, participant_codes, participant_groups), `services/schema` (sidecar_values, subject_recordings) |
| enrich | `remote/` (paper_*, dataset_links, site_places), `ingest/backfill`, `services/indexing` |
| index | `remote/dataset_facets`, `services/schema/precomputed.py`, `services/fulltext/vectors.py`, `services/indexing/text_embeddings.py`, `vocabulary` indexes |
