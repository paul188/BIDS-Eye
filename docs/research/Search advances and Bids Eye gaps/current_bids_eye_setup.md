# Current search and retrieval setup of Bids-Eye (codebase reading, 2026-11-13)

Reading notes for this file:

- Sources are files in `<repository>`. Links are relative to this notes file (`../../` is the repository root). Line numbers were read on 2026-11-13 between about 16:10 and 16:30.
- Several files are being edited by other sessions while these notes were written. `RAG/retriever.py` (function `_match_task_term`) and `benchmarks/recall/build_pool.py` (`--top-k` default) changed between two reads a few minutes apart. Line numbers in uncommitted files (`RAG/retriever.py`, `RAG/text_terms.py`, `LLM_preprocessor/preprocess.py`, `backend/services/text_search.py`, `backend/services/rerank.py`, `benchmarks/recall/*`) may have shifted by a few lines.
- Three states must be kept apart:
  1. **Live production** (Hetzner): code around commit `3bd18c0` / checkout `3f6dd94` with local changes, database without `search_tsv`, `llm_profile`, `llm_conditions`.
  2. **Local `main` at HEAD `16ac572`**: adds full-text search, README profiles, LLM re-ranking, institution filters. Committed, not deployed.
  3. **Uncommitted work in progress**: task-term fixes, re-ranker default switched to off, larger recall query set.
- "Computed" means I ran a read-only script over repository files (no database access, nothing written to the repository except this notes file).
- No secret values were read into these notes. `.env.example` was read for variable names only.

## 1. Indexing: what is indexed per dataset, chunking, embeddings, storage

### Takeaway
A dataset is indexed as relational rows (dataset, files, participants) with normalised vocabulary codes, plus one weighted PostgreSQL `tsvector` over name, uploader fields, an LLM-written README profile and the README itself. There is no dataset embedding, no vector index and no chunking anywhere in the serving path; the only embeddings in the repository are an optional vocabulary-term fallback (not installed in the deployed image) and a benchmark-only pooling aid.

### Cited Findings

Relational index
- Three tables are shown to the SQL model: `bids_datasets` (name, accession_id, authors, license, doi, paper_references, funding, description_text, plus optional columns), `bids_objects` (subject, session, task, run, suffix, datatype, extension, `other_entities` JSONB with sidecar metadata), `bids_participants` (age, sex, handedness, diagnosis, `extra` JSONB) — [backend/constants.py:18-39, 117-163](../../backend/constants.py)
- `task`, `suffix`, `datatype` and `diagnosis` hold normalised "standard codes" (e.g. `functional_mri`, `fmri_bold`, `resting_state`), not raw BIDS values — [backend/constants.py:124-133, 156-159](../../backend/constants.py); the normalisation is done by a script that rewrites database values to the canonical code listed in `value_mappings.yaml` — [DB Preprocessing/Normalize_DB/apply_canonical_codes.py:1-25](../../DB%20Preprocessing/Normalize_DB/apply_canonical_codes.py)
- Optional dataset columns, added by migrations and backfills: `institutions` (TEXT[]), `readme_text`, `dx_status`, `study_domain`, `study_design`, `age_min`, `age_max`, `size_bytes` — [backend/constants.py:43-87](../../backend/constants.py)
- A column is shown to the SQL model only if it exists and at least 5% of datasets have a value (`MIN_COVERAGE = 0.05`), checked once at backend startup — [backend/services/schema_capabilities.py:36-38, 125-173](../../backend/services/schema_capabilities.py)
- `institutions` has a GIN index — [crawlers/migrate_add_institutions.sql:10](../../crawlers/migrate_add_institutions.sql)

Text collected per dataset
- README, uploader fields (`dxStatus`, `studyDomain`, `studyDesign`, species, ages), size and deprecation come from one OpenNeuro GraphQL request per batch of 12 datasets — [crawlers/openneuro-crawler/remote/openneuro_metadata.py:52-57, 107-110](../../crawlers/openneuro-crawler/remote/openneuro_metadata.py)
- README is stored whole up to 50,000 characters; a longer one keeps the first and last 25,000 characters. The code comment says "READMEs are only searched, never sent to an LLM" (written before the profile step existed) — [crawlers/openneuro-crawler/remote/openneuro_metadata.py:59-63, 271-273](../../crawlers/openneuro-crawler/remote/openneuro_metadata.py)
- There is no chunking of README text: one row and one tsvector per dataset — [crawlers/migrate_add_search_tsv.sql:41-54](../../crawlers/migrate_add_search_tsv.sql)

Full-text index (local HEAD, not in production)
- `bids_datasets.search_tsv` is a `GENERATED ALWAYS ... STORED` tsvector with the `english` configuration and four weights: A = name; B = dx_status, study_domain, study_design, description_text, llm_conditions; C = llm_profile; D = readme_text. "/" is translated to a space first. Index: `USING GIN (search_tsv)` — [crawlers/migrate_add_search_tsv.sql:41-57](../../crawlers/migrate_add_search_tsv.sql)
- Two older GIN expression indexes on `name` and `description_text` exist but "were never used (the generated SQL searched with ILIKE)" — [crawlers/migrate_add_search_tsv.sql:65-68](../../crawlers/migrate_add_search_tsv.sql), [crawlers/migrate_add_description_text.sql:18-24](../../crawlers/migrate_add_description_text.sql)
- Live production schema has no `search_tsv`, `llm_profile` or `llm_conditions` — [benchmarks/recall/results/2026-11-13_local_candidate_deploy.md:13-14](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)

LLM-generated README profile (local HEAD, not run on production)
- One LLM call per dataset at index time reads name, uploader fields, description and README (README cut at 16,000 characters) and returns JSON: `summary`, `conditions` (term, role, evidence quote), `species`, `age_groups`, `topics`, `paradigms` (term, evidence quote) — [backend/services/readme_profile.py:43-46, 53-85, 144-158](../../backend/services/readme_profile.py)
- Prompt: system prompt "You catalogue neuroimaging datasets for a search engine … Record only what the text states. Never guess."; summary "At most 90 words" in "standard terms"; six condition roles (patients, model, controls, excluded, measured, mentioned); up to 6 topics and 6 paradigms — [backend/services/readme_profile.py:87-130](../../backend/services/readme_profile.py)
- Summary is hard-capped at 120 words after parsing — [backend/services/readme_profile.py:294-297](../../backend/services/readme_profile.py)
- Every condition and paradigm quote is checked against the input: exact match after normalisation, all parts of an elided quote, or RapidFuzz `partial_ratio >= 92` for quotes of 20+ characters. Unverified facts are stored but not used for search — [backend/services/readme_profile.py:227-249, 12-14](../../backend/services/readme_profile.py)
- `llm_conditions` holds only verified conditions with role `patients` or `model`; `llm_profile` is summary + "Topics:", "Paradigms:", "Population:", "Conditions studied:" lines — [backend/services/readme_profile.py:48-50, 190-213](../../backend/services/readme_profile.py)
- Studied conditions are mapped to canonical diagnosis codes with the search vocabulary resolver and stored in `bids_dataset_facts` (kind, term, role, code, score, evidence, verified) — [backend/services/readme_profile.py:312-346](../../backend/services/readme_profile.py), [crawlers/migrate_add_readme_profiles.sql:28-41](../../crawlers/migrate_add_readme_profiles.sql)
- Runner defaults: model `gemini-3.8-flash` (env `README_PROFILE_MODEL`), temperature 0.0, max 4,096 output tokens, 120 s call timeout, no Claude fallback, 6 parallel workers; incremental through a SHA-256 hash of prompt version + input (`PROFILE_VERSION = 1`) — [scripts/extract_readme_profiles.py:52, 125-138, 187](../../scripts/extract_readme_profiles.py), [backend/services/readme_profile.py:40-41, 160-162](../../backend/services/readme_profile.py)
- The profile backfill has not been run against production; the deploy log says not to run it without the owner's explicit approval because it sends dataset metadata to Gemini — [benchmarks/recall/results/2026-11-13_local_candidate_deploy.md:85-88](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)

Embeddings and vector storage
- No dataset embeddings are stored. A repository-wide search for `pgvector`, `hnsw`, `ivfflat`, `faiss`, `chroma`, `qdrant` in code found only tsvector-related files. The database image is plain `postgres:16` — [docker-compose-hetzner.yml:90-91](../../docker-compose-hetzner.yml)
- Vocabulary-term embedding fallback (not dataset retrieval): tier 1 `FremyCompany/BioLORD-2023-C` with cosine >= 0.75, tier 2 `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` with cosine >= 0.65; it embeds vocabulary labels and synonyms, caches them as `.npz`, and takes the single best label by a NumPy dot product over L2-normalised vectors — [RAG/retriever.py:198-204, 246-294](../../RAG/retriever.py), [RAG/yaml_to_llamaindex.py:320-402](../../RAG/yaml_to_llamaindex.py)
- That fallback needs `sentence-transformers`, which is only an optional extra (`pip install -e ".[embeddings]"`) and is absent from the pinned constraints; the benchmark script states "the deployed image … does not install sentence-transformers" — [backend/pyproject.toml:27-33](../../backend/pyproject.toml), [backend/constraints.txt](../../backend/constraints.txt) (no `sentence-transformers` or `torch` line), [benchmarks/eval_rag.py:333-337](../../benchmarks/eval_rag.py)
- Stored resolver benchmark results show the embedding path resolved 0% of terms (`embed_pct: 0.0` for every field) — [benchmarks/results/rag_metrics.json](../../benchmarks/results/rag_metrics.json), [benchmarks/results/rag_metrics_200.json](../../benchmarks/results/rag_metrics_200.json)
- Benchmark-only dataset embeddings (untracked file, in progress): model `BAAI/bge-base-en-v1.5`; one vector per dataset over name, dx_status, study_domain, study_design, modalities, first 20 task codes, description[:600], README[:1800]; normalised float32 saved to `doc_emb.npy`; "About 15 minutes on a laptop CPU" — [benchmarks/recall/embed_datasets.py:9-11, 20, 23-32, 45-49](../../benchmarks/recall/embed_datasets.py)
- These vectors are used only to add candidates to the judging pool (brute-force dot product, query prefix "Represent this sentence for searching relevant passages: "), citing ACORDAR 2.0 as the precedent — [benchmarks/recall/build_pool.py:133-154](../../benchmarks/recall/build_pool.py)

Vocabulary (the "RAG" knowledge base)
- `RAG/value_mappings.yaml` is 66,839 lines; `RAG/cognitive_atlas_constructs.yaml` 7,704 lines (computed with `wc -l`) — [RAG/value_mappings.yaml](../../RAG/value_mappings.yaml), [RAG/cognitive_atlas_constructs.yaml](../../RAG/cognitive_atlas_constructs.yaml)
- Computed by importing `RAG/yaml_to_llamaindex.py`: lookup strings → distinct leaf codes: diagnosis 2,404 → 119; task 23,268 → 1,158; suffix 1,334 → 61; datatype 232 → 13; cognitive_construct 1,733 → 916. Group keys: diagnosis 541, task 543, cognitive_construct 506. `measures_db` links 193 constructs to 353 task links — [RAG/yaml_to_llamaindex.py:219-306](../../RAG/yaml_to_llamaindex.py)
- `RAG/name_index.json` holds 6,874 author strings and 1,506 funding strings (computed); it has no `institutions` key, institution names are loaded from the database at startup — [RAG/name_index.json](../../RAG/name_index.json), [backend/main.py:66-69](../../backend/main.py)

### Inferences
- Document representation is "one record = one dataset". Long READMEs are neither chunked nor passage-scored, so a relevant passage deep in a long README can only contribute through the lowest tsvector weight (D).
- The LLM profile is the project's substitute for document expansion / vocabulary normalisation at index time (comparable in role to doc2query-style expansion), with a quote check as a hallucination guard.
- BioLORD-2023-C, SapBERT and bge-base-en-v1.5 are all BERT-base models and should produce 768-dimensional vectors, but no file in the repository states a dimension; this figure is from general knowledge, not from the code.

### Gaps
- Embedding dimensions are not stated anywhere in the code.
- Whether `sentence-transformers` is installed in the actually running production container could not be checked (no server access used); the statement rests on `pyproject.toml`, `constraints.txt` and the comment in `eval_rag.py`.
- The `BIDS-SQL` submodule directory is empty in this checkout, so the ORM models, the ingestion pipeline (`input_pipeline.py`) and any indexes on `bids_objects` / `bids_participants` could not be read. The `.gitmodules` URL points at a different owner than the real repository — [crawlers/openneuro_metadata_plan.md:331-332](../../crawlers/openneuro_metadata_plan.md)
- How many datasets would get an LLM profile, and the profile quality, are unknown: no profile output is stored in the repository.

## 2. Query understanding: how a question is processed

### Takeaway
A question goes through two LLM calls (structured intent extraction, then SQL generation) with a deterministic vocabulary resolver in between that turns user terms into canonical codes and pre-built SQL fragments. What the README calls "RAG" is term-to-code resolution by exact and fuzzy string matching, not retrieval of documents for generation. There is no LLM query rewriting, no multi-query expansion and no conversation context.

### Cited Findings

Pipeline shape
- Stages: (1) LLM preprocessing → `QueryPlan`; (2) vocabulary resolution → canonical codes; (3) LLM SQL generation from augmented question + schema + few-shot examples; (4) SQL rewrite service; (5) LLM error corrector for SQL that fails at runtime — [backend/services/text_to_sql.py:6-14](../../backend/services/text_to_sql.py)
- The API accepts only `question` (max 2,000 characters); the frontend sends `{ question }` with no history — [backend/schemas.py:72-73](../../backend/schemas.py), [frontend/src/api/index.ts:101-102](../../frontend/src/api/index.ts)

LLM calls and models
- One shared client walks a cascade: `gemini-2.5-flash` → `gemini-2.5-pro` → `gemini-2.5-flash-lite` → `gemini-2.0-flash` → Anthropic fallback (only if `ANTHROPIC_API_KEY` is set) — [LLM_preprocessor/llm_client.py:44-49, 73-105](../../LLM_preprocessor/llm_client.py)
- Anthropic fallback default in code is `claude-haiku-4-5`, chosen for speed ("Sonnet took ~30s on the large SQL prompt and blew past Cloudflare's ~100s request limit") — [LLM_preprocessor/llm_client.py:50-55](../../LLM_preprocessor/llm_client.py); the module docstring and `.env.example` still say `claude-sonnet-4-6` — [LLM_preprocessor/llm_client.py:10-11, 28](../../LLM_preprocessor/llm_client.py), [.env.example:9-11](../../.env.example)
- Retry policy: first two Gemini tiers get 2 attempts with a 2 s wait, later tiers one attempt; per-call timeout 12 s (`GEMINI_CALL_TIMEOUT_SECONDS`); wall-clock budget for all Gemini tiers 12 s (`GEMINI_BUDGET_SECONDS`); Anthropic call timeout 20 s — [LLM_preprocessor/llm_client.py:93-96, 138-140, 151, 218-219](../../LLM_preprocessor/llm_client.py)
- The cascade can be overridden with `GEMINI_MODEL_CASCADE` — [LLM_preprocessor/llm_client.py:80-84](../../LLM_preprocessor/llm_client.py)

Stage 1: intent extraction
- Temperature 0.1; the user prompt contains the question and the full JSON schema of `QueryPlan`; output is validated with Pydantic — [LLM_preprocessor/preprocess.py:577, 600-622](../../LLM_preprocessor/preprocess.py)
- `QueryPlan` fields: `query_family` (19 families), `natural_language_summary`, participant `groups` (diagnosis_terms, task_terms, sex, handedness, age_min/max, min_subjects, extra fields), `scan_requirements` (scan_terms, required, same_subject), author_names, name_search, description_search, license_search, doi_required, funding_terms, institution_terms, excluded_institution_terms, metadata_filters, max/min_size_gb, min_sessions, count_comparison, result_limit, order_by — [LLM_preprocessor/preprocess.py:78-106, 147-327](../../LLM_preprocessor/preprocess.py)
- The system prompt (about 180 lines) tells the model its job is "STRUCTURAL ONLY": do not guess codes, put all scan/modality/task terms in `scan_terms` without classifying them, split conjunctions into separate requirements, route qualitative modifiers to `description_search`, keep institution names apart from scales, atlases and study names — [LLM_preprocessor/preprocess.py:389-567](../../LLM_preprocessor/preprocess.py)
- In progress (uncommitted): a new prompt paragraph tells the model that broad paradigm concepts (memory, language, reward processing, decision making, …) are scan terms even when phrased as "assessments" — [LLM_preprocessor/preprocess.py:411-417](../../LLM_preprocessor/preprocess.py)

Stage 2: vocabulary resolution (`MetadataRetriever`)
- Order for vocabulary fields: exact match (group before leaf, with plural/possessive variants) → exact match after dropping filler words → pooled fuzzy match with RapidFuzz `WRatio` → embedding fallback — [RAG/retriever.py:6-22](../../RAG/retriever.py), and `_match_yaml_term` at [RAG/retriever.py:569 ff.](../../RAG/retriever.py)
- Thresholds: `_SEMANTIC_THRESHOLD = 80`; `_TASK_SEMANTIC_THRESHOLD = 88`; `_MIN_FUZZY_SCORE = 88` (applied to every field as `max(_sem, _MIN_FUZZY_SCORE)`); name fields `token_set_ratio >= 60`; synonym weight penalty `threshold + (1 - weight) * _WEIGHT_BOOST` with `_WEIGHT_BOOST = 8` (the comment's worked examples use 15) — [RAG/retriever.py:114, 122, 157-164, 186-196](../../RAG/retriever.py)
- Guards added after concrete failures: containment must align with word boundaries ("als" in "cerebral palsy"); keys shorter than 3 characters are excluded from fuzzy matching; animal-model diagnoses are reachable only when the term mentions animals; the bucket code `entities_and_processing_keys` is never returned because "reward processing" matched it and returned all 1,719 datasets — [RAG/retriever.py:166-183, 306-326](../../RAG/retriever.py)
- Scan terms are resolved against datatype, suffix and task at once; a fixed list of pure modality terms skips the task field and a list of generic imaging terms skips task and suffix — [RAG/retriever.py:129-155](../../RAG/retriever.py), `retrieve_scan_terms` at [RAG/retriever.py:839 ff.](../../RAG/retriever.py)
- Task terms: construct expansion via Cognitive Atlas constructs → task codes (`measures_db`); in progress (uncommitted), scaffold words "task/paradigm/assessment" are stripped and exact, scaffolded and construct matches are unioned so that "decision making" and "decision making tasks" resolve alike — [RAG/retriever.py:354-437, 477-554](../../RAG/retriever.py)
- Match scores are normalised to 0–1 (exact 1.0, fuzzy WRatio/100, embedding cosine) and passed on for ranking — docstring of `_match_yaml_term` at [RAG/retriever.py:569-577](../../RAG/retriever.py)
- Resolved codes are checked against the live database (`SELECT DISTINCT col … = ANY(codes)` over a new psycopg2 connection per field/term); codes with zero rows are reported to the SQL model as `DB MISS` — `db_verify_codes` at [RAG/retriever.py:793-836](../../RAG/retriever.py), [LLM_preprocessor/preprocess.py:1244-1260, 1110-1127](../../LLM_preprocessor/preprocess.py)
- Institutions (commit `16ac572`): no embeddings on purpose ("a string-matching problem, not a semantic one"); normalised token phrase match, curated alias groups (MIT, NIH, UCL, MPI, …), one-edit tolerance for tokens of 6+ letters, fallback to distinctive-token match; scores 1.0 / 0.9 / 0.8, alias factor 0.95; at most 60 names per term — [RAG/institution_index.py:8-35, 54-69, 96-140](../../RAG/institution_index.py)

Augmented question (what the SQL model receives)
- The resolver output is rendered as ready-made SQL fragments under the header "[Resolved DB filters — copy each filter expression verbatim into the SQL WHERE clause]" — [LLM_preprocessor/preprocess.py:1132-1137](../../LLM_preprocessor/preprocess.py)
- Diagnosis: `(EXISTS (… p2.diagnosis IN (codes)) OR text_match('<alternatives>', 'short'))`, because "most datasets about a disease have no diagnosis rows" — [LLM_preprocessor/preprocess.py:924-939](../../LLM_preprocessor/preprocess.py)
- Diagnosis alternatives: the user's own terms, then label and synonyms of the best code, then labels of other codes; generic words ("disease", "disorder") dropped from the user's term; synonyms need a part of 6+ letters; subsumed alternatives removed; cap 16 — [RAG/text_terms.py:60-63, 83-89, 227-289](../../RAG/text_terms.py)
- Scan terms: `EXISTS` on `bids_objects` with datatype/suffix ORed; task codes in a separate `EXISTS`; in progress (uncommitted) each task `EXISTS` is ORed with a `loose` `text_match` built from the task phrase minus context words — [LLM_preprocessor/preprocess.py:967-1037](../../LLM_preprocessor/preprocess.py), [RAG/text_terms.py:73-81, 144-164](../../RAG/text_terms.py)
- Institutions: `(d.institutions && ARRAY[...]::text[] OR text_match('…', 'short'))`; exclusion uses `NOT COALESCE(d.institutions && ARRAY[...], false)` — [LLM_preprocessor/preprocess.py:780-852](../../LLM_preprocessor/preprocess.py)
- Unresolved terms: a "[VOCABULARY MISS …]" block with one `loose` `text_match()` per term — [LLM_preprocessor/preprocess.py:1081-1108](../../LLM_preprocessor/preprocess.py)
- `description_search` → `text_match('<keyword>')` (all fields); `name_search` → `d.name ILIKE '%…%'`; size → `d.size_bytes` bounds; min_subjects → `HAVING COUNT(DISTINCT o.subject) >= N` — [LLM_preprocessor/preprocess.py:1055-1079](../../LLM_preprocessor/preprocess.py)
- A contradiction check adds "HARD CONTRADICTION" / "WARNING" notes — [LLM_preprocessor/preprocess.py:947-965](../../LLM_preprocessor/preprocess.py)

Stage 3: SQL generation
- Temperature 0.0; prompt sections: Role, Task (`[QUESTION]…[/QUESTION]`), Instructions (critical rules on normalised codes, diagnosis fallback, vocabulary miss, the `text_match` macro, required query structure with `SELECT {{COLS}}`), Examples, Database Schema, `[SQL]` — [backend/services/text_to_sql.py:238-328](../../backend/services/text_to_sql.py)
- Few-shot selection: 5 examples per query (`n=5` at the call site, default 8) from a pool of 317 examples in 29 families (computed), ranked by the tuple (overlap of resolved codes with the example's meta tags, content-word overlap with the question, family priority). Selection is lexical; no embeddings — [backend/services/text_to_sql.py:88-151, 369-372](../../backend/services/text_to_sql.py), [backend/few_shot_examples.json](../../backend/few_shot_examples.json)
- Examples whose SQL uses a column the database lacks are skipped — [backend/services/text_to_sql.py:110-113](../../backend/services/text_to_sql.py)

Stage 4 and 5: rewriting and correction
- Rewrite steps: extract SQL; replace the projection with a fixed column list; strip hallucinated outer `o.task/datatype/suffix = '…'` filters; expand `task ILIKE '%naturalistic%'` to a hard-coded task list and drop vague ones ("cognitive", "social", …); move participant counts to `HAVING`; inject missing vocabulary-miss filters; expand `text_match()` — [backend/services/sql_rewriter.py:199-213, 85-118](../../backend/services/sql_rewriter.py)
- If the COUNT query fails, the SQL and the PostgreSQL error go back to the LLM once; a second failure or an unchanged answer switches to the fallback SQL — [backend/routers/query.py:127-173](../../backend/routers/query.py), [backend/services/text_to_sql.py:185-212](../../backend/services/text_to_sql.py)
- Fallback SQL: all datasets ordered by name, `LIMIT 200`; used when no key is set, all LLM tiers fail, or the pipeline exceeds its deadline — [backend/services/sql_rewriter.py:59-66](../../backend/services/sql_rewriter.py), [backend/services/text_to_sql.py:424-449](../../backend/services/text_to_sql.py)

Legacy helpers named in the task
- `sql_expander.py` (expands broad concept keys in SQL into code lists) and root-level `value_mappings.py` (YAML-backed lookup tables) exist, but a grep finds no import of `sql_expander` from the backend, `LLM_preprocessor` or `RAG`; `value_mappings` is imported only by `DB Preprocessing` scripts. The active path gets group expansion from the resolver instead — [sql_expander.py:41-75](../../sql_expander.py), [value_mappings.py:62-91](../../value_mappings.py), [RAG/retriever.py:78-87](../../RAG/retriever.py)
- `BIDS-SQL/` is an empty submodule directory in this checkout — [.gitmodules](../../.gitmodules)

### Inferences
- The LLM never chooses codes or writes text predicates itself; it copies fragments. Retrieval quality therefore depends mostly on the deterministic resolver and on the intent parser placing each term in the right field. The deploy log's regression ("assessments related to memory" became `text_match('memory assessments')`) is an example of the second failure mode.
- Query expansion exists only in two forms: vocabulary synonyms for diagnoses (up to 16 OR-alternatives) and PostgreSQL English stemming. There is no expansion for free-text topics that the vocabulary does not know.
- Because filters are ANDed boolean predicates, one misrouted or over-specific term removes relevant datasets entirely; it cannot be compensated by ranking.

### Gaps
- Token counts and cost per query are not recorded anywhere.
- Which cascade tier actually answers in production (log line `llm_generate: … succeeded`) is not stored in the repository.
- `QueryPlan` validation failure handling (malformed JSON from the LLM) was not traced beyond `model_validate_json` raising; whether that ends in the fallback sample or an HTTP 500 was not determined.

## 3. Retrieval: dense, full-text, fusion, candidate pools

### Takeaway
Retrieval is a single LLM-generated SQL query: boolean structured filters ORed/ANDed with PostgreSQL full-text predicates. There is no dense retrieval of datasets and no fusion of separate candidate lists. Ranking is an unweighted sum of a structured code-match score and a `ts_rank_cd` text rank, then subject count. On production the full-text column does not exist, so text terms fall back to `ILIKE` on short columns and there is no text rank.

### Cited Findings

No dense retrieval in the serving path
- `RAG/retriever.py` describes itself as a "Unified metadata retriever": it resolves terms to codes and names; it returns no datasets — [RAG/retriever.py:1-37](../../RAG/retriever.py)
- The project README lists search logic as "Natural-language to SQL translation with RAG / rule-based resolution" — [README.md:42](../../README.md)

Full-text search (local HEAD)
- `text_match('<alternatives>'[, '<mode>'])` is a macro the SQL model copies; the backend expands it to `d.search_tsv @@ to_tsquery('english', '<query>')` — [backend/services/text_search.py:14-21, 356-397](../../backend/services/text_search.py), [RAG/text_terms.py:15-29](../../RAG/text_terms.py)
- Grammar: alternatives separated by `|` (any may match); words inside a term are ANDed; hyphenated compounds must be adjacent (`<->`); own stopword list of 15 function words; accents and possessives folded — [RAG/text_terms.py:53-57, 94-130](../../RAG/text_terms.py), [backend/services/text_search.py:198-213](../../backend/services/text_search.py)
- Three scopes on one column through tsquery weight labels: `all` and `loose` = every field; `short` = `:AB` (name, uploader fields, description, llm_conditions); name only = `:A` — [backend/services/text_search.py:71-72](../../backend/services/text_search.py)
- `loose` mode: a multi-word term requires only its rarest words — as many, rarest first, as still match at least 3 datasets (`LOOSE_MIN_MATCHES = 3`); document frequencies come from a COUNT query with a 3 s timeout; without frequencies the longest word is required — [backend/services/text_search.py:105-112, 228-273](../../backend/services/text_search.py)
- `ILIKE` on `description_text` / `readme_text` that the model writes anyway is converted to `text_match`, except URL fragments — [backend/services/text_search.py:335-353](../../backend/services/text_search.py)
- Without `search_tsv` (production today): `text_match` expands to `ILIKE '%word%'` on `name`, `description_text` and, if populated, `dx_status`, `study_domain`. README text is left out on purpose ("a plain substring match on it is noisy"), and there is no text rank — [backend/services/text_search.py:28-29, 315-332](../../backend/services/text_search.py), [backend/services/schema_capabilities.py:103-114](../../backend/services/schema_capabilities.py)

Ranking
- Rank function: `ts_rank_cd('{0.05, 0.4, 0.6, 1.0}', search_tsv, to_tsquery('english', q), 32)`; weights are for D, C, B, A = README 0.05, LLM profile 0.4, short fields 0.6, name 1.0; normalisation 32 maps rank to rank/(rank+1), i.e. 0..1 — [backend/services/text_search.py:65-69, 405-412](../../backend/services/text_search.py)
- The rank query differs from the filter query: it always covers all fields, and in `loose` mode ORs every word — [backend/services/text_search.py:286-296](../../backend/services/text_search.py)
- `relevance_score` = sum of the resolver scores of the resolved codes (diagnosis, task, datatype, suffix) that the dataset actually has, via a `matched_codes` VALUES CTE and `EXISTS` — [backend/services/sql_rewriter.py:586-648](../../backend/services/sql_rewriter.py)
- Final order: `ORDER BY relevance_score + text_rank DESC, subject_count DESC NULLS LAST` — [backend/services/sql_rewriter.py:660-670](../../backend/services/sql_rewriter.py)
- Ranking is skipped when the user asked for an order or a top N (`apply_relevance = result_limit is None and order_by is None`) — [backend/services/text_to_sql.py:390-391](../../backend/services/text_to_sql.py)

Result set and paging
- The result is every row that satisfies the SQL; there is no top-k cut. A COUNT gives the total; pages are 20 by default, 100 at most — [backend/routers/query.py:81-84, 238-277](../../backend/routers/query.py), [backend/services/sql_rewriter.py:215-269](../../backend/services/sql_rewriter.py)
- The translated query is cached in process memory under a `query_id` (TTL 30 minutes, 500 entries) so later pages need no LLM call; the cache is correct only for a single uvicorn worker — [backend/services/query_cache.py:13-17, 29-30](../../backend/services/query_cache.py)

Apparent wiring gap for the text rank
- `rewrite_generated_sql` returns `rank_tsquery`, and the router reads `translation.rank_tsquery`, but `_run_local` builds `TextToSQLResult(sql=…, explanation=…, scored_filters=…, apply_relevance=…, params=…)` without passing `rank_tsquery`; `grep rank_tsquery backend/services/text_to_sql.py` returns nothing, at HEAD as well as in the working tree — [backend/services/sql_rewriter.py:213](../../backend/services/sql_rewriter.py), [backend/services/text_to_sql.py:397-403](../../backend/services/text_to_sql.py), [backend/routers/query.py:294-302](../../backend/routers/query.py), [backend/schemas.py:65-67](../../backend/schemas.py)
- Tests cover `rank_tsquery` at the rewriter and `build_page_sql` level only — [backend/tests/test_text_search.py:306-364](../../backend/tests/test_text_search.py)

### Inferences
- Read literally, the code leaves `cached.rank_tsquery` at `None` on the API path, so the `ts_rank_cd` ordering would never be applied even on a database with `search_tsv`; the order would be code-match score, then subject count. I did not execute the pipeline, so this is a reading of the code, not an observed behaviour. It deserves a check before any ranking comparison.
- The combination is neither Reciprocal Rank Fusion nor a tuned weighted sum: two scores on different scales are added (code score can exceed 1 when several codes match; text rank is below 1).
- `ts_rank_cd` is cover-density ranking without inverse document frequency or document-length saturation; it is not BM25. Rare and common query words weigh the same in the rank (rarity is used only to choose required words in `loose` mode).
- Lexical matching depends on English stemming only; a dataset that describes the topic in other words is found only if the vocabulary or the LLM profile supplies the bridging term.

### Gaps
- No measurement exists of the full-text path, because every benchmark run so far used the production schema without `search_tsv` (see section 6).
- Query latency of the SQL itself on the 2.7 M-row `bids_objects` table was not measured here; the plan document reports 2–87 ms for dataset-level filters on a copy — [crawlers/openneuro_metadata_plan.md:164-175](../../crawlers/openneuro_metadata_plan.md)

## 4. Re-ranking

### Takeaway
An optional LLM re-ranker (Gemini flash-lite) grades the first 40 SQL-ranked candidates on a 0–3 scale in two parallel batches of 20 and reorders them; it never removes results. It is off by default in the working tree, has never been run in a recorded benchmark, and is not deployed.

### Cited Findings
- Models: `gemini-3.5-flash-lite`, then `gemini-2.5-flash-lite` (env `RERANK_MODEL`); thinking level `low` on Gemini 3+; temperature 0.0; max 2,048 output tokens; structured JSON output; no Claude fallback — [backend/services/rerank.py:113-122, 227-243](../../backend/services/rerank.py)
- Candidates: top `RERANK_CANDIDATES = 40` in SQL order; `RERANK_BATCH = 20` per call, calls run in parallel; whole step limited to `RERANK_TIMEOUT_SECONDS = 20`, after which re-ranking is skipped — [backend/services/rerank.py:32-40, 246-297](../../backend/services/rerank.py)
- Form: each call lists up to 20 numbered datasets and asks for an independent grade per dataset (pointwise grades inside a batched prompt), not a permutation — [backend/services/rerank.py:85-103, 189-195](../../backend/services/rerank.py)
- Scale: 3 = matches every requirement; 2 = main requirement, a secondary one not stated; 1 = related but misses a requirement; 0 = no match. The prompt adds that a condition "only excluded, measured with a questionnaire, or mention[ed] as background" does not make a dataset about it — [backend/services/rerank.py:85-99](../../backend/services/rerank.py)
- The prompt also carries "Read as: <interpretation>", the intent parser's one-sentence summary of the question — [backend/services/rerank.py:189-195](../../backend/services/rerank.py), [backend/routers/query.py:197](../../backend/routers/query.py)
- Candidate text: name (≤160 chars); the LLM profile (≤900 chars) or, without one, dx_status / study_domain / study_design and the first 700 README characters; modalities; up to 8 task codes; subject count; age range — [backend/services/rerank.py:59-60, 133-186](../../backend/services/rerank.py)
- Use of scores: order becomes judged 3, 2, 1 (ties keep SQL order) → everything outside the window in SQL order → judged 0. "Nothing is removed: a wrong judgement can cost a position, never a result." — [backend/services/rerank.py:17-21, 214-222](../../backend/services/rerank.py), SQL at [backend/services/sql_rewriter.py:250-263](../../backend/services/sql_rewriter.py)
- Caching: done once per question on the first page and stored with the cached query; later pages reuse it — [backend/routers/query.py:176-201, 259-260](../../backend/routers/query.py), [backend/services/query_cache.py:42-45](../../backend/services/query_cache.py)
- Skipped when the user asked for an order or top N, on the fallback sample, with fewer than 2 results, without a Gemini key, or on any model failure — [backend/services/rerank.py:125-128](../../backend/services/rerank.py)
- Default: off unless `RERANK_ENABLED` is "true", because "the step sends candidate descriptions (public catalogue metadata) to Gemini, which needs an explicit decision". At HEAD the default was on; the switch to off is uncommitted — [backend/services/rerank.py:29-30, 116](../../backend/services/rerank.py) (compare `git diff backend/services/rerank.py`)
- All four recorded benchmark runs have `rerank_enabled: False` (the baseline file has no meta block and predates the re-ranker); the deploy log says a re-ranking benchmark was rejected at approval review — [benchmarks/recall/results/2026-11-13_local_candidate_pre_migration.json](../../benchmarks/recall/results/2026-11-13_local_candidate_pre_migration.json), [benchmarks/recall/results/2026-11-13_local_candidate_deploy.md:85-88](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)
- The re-ranker tests could not complete on the development host (thread-pool sandbox) — [benchmarks/recall/results/2026-11-13_local_candidate_deploy.md:33-35](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)

### Inferences
- The re-ranker can only improve the order of the first 40; it cannot recover a relevant dataset that the boolean SQL filter excluded, and with result sets of several hundred rows (e.g. 414 for EEG) it sees a small share.
- Datasets judged 0 are sent behind all unjudged datasets, so a wrong 0 moves a dataset from page 1 to the very end of a long list.
- No cross-encoder or other local re-ranking model is used; the step depends on an external API and on the explicit data-sharing decision.

### Gaps
- No effectiveness, latency or cost numbers for the re-ranker exist in the repository.
- The grade scale is not calibrated against the benchmark's relevance labels; agreement between re-ranker grades and the Claude Sonnet judge is unmeasured.

## 5. Answer generation and result presentation

### Takeaway
There is no generated answer. The response is a count message, the generated SQL, a one-sentence interpretation, and dataset cards.

### Cited Findings
- Response message is the fixed string "Found {total} dataset(s) matching your query."; `translation` (SQL, explanation, flags) is returned "for debugging" — [backend/routers/query.py:325-334](../../backend/routers/query.py), [backend/schemas.py:85-94](../../backend/schemas.py)
- `explanation` is the intent parser's `natural_language_summary` — [backend/services/text_to_sql.py:366](../../backend/services/text_to_sql.py)
- Dataset card fields: name, accession id with OpenNeuro link, deprecated tag and reason, institutions, `description_text` clamped to three lines, subject count, participants (max 50 per dataset from the API) — [frontend/src/components/DatasetCard.vue:39-110](../../frontend/src/components/DatasetCard.vue), [backend/routers/query.py:84, 204-229](../../backend/routers/query.py)
- The SQL is shown to the user in the result list — [frontend/src/components/DatasetList.vue:73-83](../../frontend/src/components/DatasetList.vue)
- The projection returned by search is fixed (id, name, accession_id, bids_version, dataset_type, source_type, remote_url, validation_status, authors, institutions, description_text, subject_count); `relevance_score`, `text_rank`, re-ranker grades and the LLM profile are not part of `DatasetSchema` — [backend/services/sql_rewriter.py:53-58](../../backend/services/sql_rewriter.py), [backend/schemas.py:26-45](../../backend/schemas.py)
- Deprecated datasets are still returned, with a tag, "neither hidden nor ranked lower" — [crawlers/openneuro_metadata_plan.md:156-157, 328-329](../../crawlers/openneuro_metadata_plan.md)

### Inferences
- Since `description_text` is filled for only 37 datasets (section 7), most cards show no descriptive text; the README and the LLM profile are searchable but not displayed, and there are no match snippets or highlights (no `ts_headline` call exists in the code).
- The user gets no per-result reason for a match beyond reading the SQL.

### Gaps
- Frontend behaviour was read from component source only; the running UI was not inspected.

## 6. Evaluation

### Takeaway
Three evaluation layers exist: a term-to-code resolver benchmark (P@1 about 0.89–0.91), an SQL-shape check suite, and since 2026-11-13 a pooled recall benchmark with LLM-judged ground truth. The recall benchmark reports recall, recall@20 and precision (no nDCG, MRR or MAP). The latest full run is 56% mean recall, 58–59% recall@20, 81–88% precision over 30 scorable questions. All runs were made without the full-text column, without README profiles and without the re-ranker, so the newest search features are unmeasured.

### Cited Findings

Resolver benchmark (`benchmarks/eval_rag.py`)
- Measures `MetadataRetriever.retrieve_for_field` against term → expected-code entries: pass (any expected code returned), top-1 hit, recall@3, resolution path, latency — [benchmarks/eval_rag.py:45-78](../../benchmarks/eval_rag.py)
- `rag_terms.jsonl`: 177 entries (68 diagnosis, 64 task, 28 datatype, 12 suffix, 5 name; 68 formal, 66 informal, 33 abbreviation, 10 compound) (computed) — [benchmarks/ground_truth/rag_terms.jsonl](../../benchmarks/ground_truth/rag_terms.jsonl)
- Stored result, 177 entries: overall P@1 0.893, recall@3 0.910, pass rate 0.910; by field P@1: datatype 0.964, diagnosis 0.926, suffix 0.917, task 0.891, name 0.0 (5 entries, all unresolved); paths: 75.1% exact, 22.0% fuzzy, 0% embedding, 2.8% unresolved; by variant pass rate: formal 0.941, informal 0.879, abbreviation 0.879, compound 1.0 — [benchmarks/results/rag_metrics.json](../../benchmarks/results/rag_metrics.json)
- Stored result, 225 entries (`rag_terms_200.jsonl`: 132 task, 49 diagnosis, 27 suffix, 17 datatype): overall P@1 0.911; task 0.879, diagnosis 0.918, datatype 1.0, suffix 1.0; 84.9% exact, 15.1% fuzzy, 0% embedding — [benchmarks/results/rag_metrics_200.json](../../benchmarks/results/rag_metrics_200.json)
- In progress (uncommitted): flags `--weights uniform` and `--no-embeddings`, and a fix reading the YAML key `weight` instead of `confidence` in the calibration table — [benchmarks/eval_rag.py:259-264, 328-337](../../benchmarks/eval_rag.py)

SQL-shape checks
- `RAG/run_query_eval.py` holds curated questions with `expected_min`, `must_contain`, `must_not` SQL fragments and classifies outcomes as PASS / ZERO / ILIKE / WRONG_SQL / PARTIAL; `benchmarks/eval_pipeline.py` reuses them through the API and adds a schema-hallucination check — [RAG/run_query_eval.py:1-45](../../RAG/run_query_eval.py), [benchmarks/eval_pipeline.py:1-41](../../benchmarks/eval_pipeline.py)
- No stored output of these two scripts was found; `benchmarks/results/` contains only the two `rag_metrics*.json` files.

Recall benchmark: design
- Committed query set: 35 questions = 17 from the bidseye.xyz user log (June–October 2026, lightly normalised) + 18 probes for known weaknesses; each has a written criterion `relevant_if` and pool signals — [benchmarks/recall/README.md:7](../../benchmarks/recall/README.md), [benchmarks/recall/queries.yaml:1-27](../../benchmarks/recall/queries.yaml)
- Pooling: candidates are all datasets hit by generous signals (regexes over name, description, README, dx_status, study_domain; diagnosis and task codes; age bounds), filtered by required modality; every candidate is judged; datasets outside the pool count as not relevant; three questions are structural and computed exactly — [benchmarks/recall/README.md:14-22](../../benchmarks/recall/README.md), [benchmarks/recall/build_pool.py:102-130](../../benchmarks/recall/build_pool.py)
- Judge: "The 1,514 candidates of the 2026-11-13 snapshot were judged by an LLM (Claude Sonnet) reading each dataset's metadata and README excerpts, not by a person. Spot checks found the labels sound, but treat them as a first version" — [benchmarks/recall/README.md:24-28](../../benchmarks/recall/README.md); `ground_truth.json` records "not yet reviewed by a human" — [benchmarks/recall/ground_truth.json](../../benchmarks/recall/ground_truth.json)
- Judge evidence card: name, uploader fields, modalities, up to 25 tasks, diagnoses, ages, subject count, description[:500], README head (600 chars) and up to 3 README snippets (±140 chars) around pool keywords — [benchmarks/recall/build_pool.py:30-32, 157-189](../../benchmarks/recall/build_pool.py)
- Label counts (computed): 1,514 judgments over 30 questions: 866 relevant, 559 not relevant, 89 unsure; ground truth has 35 questions (32 judged, 3 structural) and 2,432 relevant entries in total including the structural ones — [benchmarks/recall/judgments.jsonl](../../benchmarks/recall/judgments.jsonl), [benchmarks/recall/ground_truth.json](../../benchmarks/recall/ground_truth.json)
- Harness: each question runs through the same code path as a user request (intent, resolver, SQL generation, rewrite, COUNT with self-correction, ranked page query), keeps the full ranked list, uses read-only transactions; about 30 s per question — [benchmarks/recall/eval_recall.py:15-19, 94-149](../../benchmarks/recall/eval_recall.py), [benchmarks/recall/README.md:41](../../benchmarks/recall/README.md)
- Metrics: recall; lenient recall (relevant + partially relevant); recall@20 = relevant in first 20 / min(relevant, 20); precision = relevant returned / judged returned; count of returned-but-unjudged; number of questions that found none. No rank-sensitive graded metric (nDCG, MRR, MAP) — [benchmarks/recall/eval_recall.py:159-192](../../benchmarks/recall/eval_recall.py)
- Stated noise level: "LLM answers vary slightly between runs, so treat differences of one or two datasets on a single question as noise" — [benchmarks/recall/README.md:47-49](../../benchmarks/recall/README.md)

Recall benchmark: recorded numbers (scored with `eval_recall.py score`, read-only)

| Run | File | Code / database | Questions scored | Mean recall | Recall@20 | Precision | Found none | Fallback samples |
|---|---|---|---|---|---|---|---|---|
| Production baseline | `2026-11-13_production_3bd18c0.json` | production `3bd18c0`, live DB | 30 of 35 | 56% | 59% | 81% | 5 | 4 |
| Local candidate | `2026-11-13_local_candidate_pre_migration.json` | `78c27a4` + uncommitted work, live DB without `search_tsv`, `--no-rerank` | 30 of 35 | 56% | 58% | 88% | 5 | 1 |
| Task fixes (subset) | `2026-11-13_local_candidate_task_fixes.json` | label `local-78c27a4-task-fix`, same DB, no rerank | 4 | 60% | 45% | 87% | 0 | 0 |
| Smoke | `2026-11-13_candidate_pre_migration_smoke.json` | one question (`u11_diffusion_adhd`) | 1 | 100% | 100% | 100% | 0 | 0 |

— [benchmarks/recall/results/](../../benchmarks/recall/results/), baseline table also in [2026-11-13_production_3bd18c0.txt:1-44](../../benchmarks/recall/results/2026-11-13_production_3bd18c0.txt), comparison in [2026-11-13_local_candidate_deploy.md:44-60](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)

- Five of the 35 questions have no relevant dataset in the catalogue (Alzheimer fMRI, sickle cell, ASL autism, MRS TBI, fetal) and are excluded from the averages — [2026-11-13_production_3bd18c0.txt:40-44](../../benchmarks/recall/results/2026-11-13_production_3bd18c0.txt)
- Per-question movement, baseline → candidate: structural MRI+fMRI 11% (200-row fallback) → 100% (951 returned, 942 expected); diffusion MRI in children 0% → 67%; schizophrenia 64% → 91%; reward 100% recall with 1,719 returned → 41% with 42 returned; memory 27% → 0% (0 returned); decision making 22% → 6%; language fMRI 8% → 4%; chronic pain 73% → 55%; DBS 100% → 50% — scored output of the two files above, and [2026-11-13_local_candidate_deploy.md:48-60](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)
- After the uncommitted task fixes, on four questions: memory recall 91% (R@20 70%, 257 returned of 198 relevant); language fMRI 39% (R@20 30%); reward 61% (R@20 60%); decision making 51% (R@20 20%) — [2026-11-13_local_candidate_deploy.md:73-82](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)
- Questions still at 0% recall in the candidate run: memory (before the fix), qMRI ageing, newborn, depression EEG (fallback after provider failures), music — scored output of `2026-11-13_local_candidate_pre_migration.json`
- Unjudged returned datasets are frequent on some questions (e.g. 90 for decision making, 56 for memory, 24 for 7T), so precision and recall there rest on an incomplete pool — scored output; [2026-11-13_local_candidate_deploy.md:80-82](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)
- Timing per question (computed from the `seconds` field): baseline mean 17.4 s, median 12.2 s, max 55.3 s; candidate mean 15.3 s, median 10.1 s, max 99.6 s — result JSON files above
- A full 35-question rerun with the task fixes is described as "now in progress"; no result file for it exists yet. Deployment is "Pending" — [2026-11-13_local_candidate_deploy.md:83-84, 123-129](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)

Recall benchmark: in progress (uncommitted)
- `queries.yaml` now holds 167 questions (computed): 21 user log, 18 probes, 20 explicit AND/OR/NOT logic (12 structural in total), 15 bioCADDIE-2016-style, 15 written from abstracts of papers linked to datasets ("DataFinder-style", LLM-written, reviewed), 78 generated from dataset READMEs across 8 question types with a seed dataset each (LLM-written, reviewed) — [benchmarks/recall/queries.yaml:28-40](../../benchmarks/recall/queries.yaml)
- Graded relevance is being added: `partially_if` → label `partially_relevant`, counted only in lenient recall — [benchmarks/recall/queries.yaml:37-39](../../benchmarks/recall/queries.yaml), [benchmarks/recall/merge_judgments.py:48-51](../../benchmarks/recall/merge_judgments.py)
- Pools of the new questions also take the nearest datasets by bge embedding (the YAML comment says 30; the `--top-k` default read 30 and then 25 within minutes) — [benchmarks/recall/queries.yaml:39-40](../../benchmarks/recall/queries.yaml), [benchmarks/recall/build_pool.py:212](../../benchmarks/recall/build_pool.py)
- `ground_truth.json` still covers only the original 35 questions and has no `partially_relevant` labels; scoring groups by source/type will only work once it is rebuilt (the scored output shows every question in group "other") — [benchmarks/recall/ground_truth.json](../../benchmarks/recall/ground_truth.json), [benchmarks/recall/eval_recall.py:232-238](../../benchmarks/recall/eval_recall.py)
- Local work files (git-ignored): `snapshot.jsonl` (1,721 datasets), `abstracts.jsonl`, `gen_cards.json` (240 cards), `generated_paper.yaml`, `generated_readme.yaml`, `manual_queries.yaml` — [benchmarks/recall/work/](../../benchmarks/recall/work/)

### Inferences
- Mean recall is unchanged (56%) between baseline and candidate because large gains on structural and age questions are offset by losses on broad task questions; the candidate's higher precision (88% vs 81%) reflects fewer fallback samples and the removal of the "returns everything" bucket code.
- Recall@20 uses min(relevant, 20) as denominator, so it is closer to a success-at-20 measure than to ranking quality; with no nDCG/MRR and binary labels, the benchmark cannot yet show whether ranking or re-ranking changes help.
- Ground truth, new questions and the pooling evidence all come from LLMs (Claude Sonnet judge; LLM-written questions), with spot checks only. Systematic judge error would move every configuration equally, but pool bias favours the keyword signals used to build the pool; the embedding pool source is the mitigation in progress.
- 30 scorable questions with stated run-to-run noise make single-digit differences in the averages uninterpretable.

### Gaps
- No recorded run with `search_tsv`, README profiles or the re-ranker enabled; their effect is unknown.
- No repeated runs, so variance is not quantified beyond the README's statement.
- No inter-annotator or human-versus-LLM agreement figure for the judgments.
- Per-source results for the 132 new questions do not exist yet (no judgments).

## 7. Corpus scale

### Takeaway
About 1,720 datasets, effectively all from OpenNeuro, with 2.7 million file rows. Free text is thin: a README for about 85% of datasets with a median near 1,400 characters, and a description for 37 datasets.

### Cited Findings
- Catalogue: 1,721 datasets, 2,709,131 BIDS objects, 75,724 participant rows — [benchmarks/recall/results/2026-11-13_local_candidate_deploy.md:9](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md) (other files say 1,722 datasets — [crawlers/openneuro_metadata_plan.md:14](../../crawlers/openneuro_metadata_plan.md))
- Source: an OpenNeuro crawler (GraphQL metadata + DataLad "ghost indexing" that clones the tree and downloads only `.json` / `.tsv` files); the code also names GIN, datasets.datalad.org and OSF as possible DataLad sources — [crawlers/openneuro-crawler/remote/datalad.py:1-22](../../crawlers/openneuro-crawler/remote/datalad.py), [crawlers/openneuro-crawler/crawler_service.py:1-20](../../crawlers/openneuro-crawler/crawler_service.py)
- In the local snapshot, 1,718 of 1,721 datasets have a `ds…` accession and 3 have none (computed) — [benchmarks/recall/work/snapshot.jsonl](../../benchmarks/recall/work/snapshot.jsonl)
- Text coverage in the snapshot (computed): README non-empty 1,463 datasets; README length median 1,398, mean 2,457, 90th percentile 5,332, max 50,003 characters; description non-empty 37 (median 218 chars); dx_status 586; study_domain 697; study_design 411; size_bytes 1,655; age_min 829; deprecated 56 — [benchmarks/recall/work/snapshot.jsonl](../../benchmarks/recall/work/snapshot.jsonl); consistent with "1,463 populated READMEs" in [2026-11-13_local_candidate_deploy.md:28-29](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md) and "The median README is ~1,400 characters" in [backend/services/readme_profile.py:43-44](../../backend/services/readme_profile.py)
- Structured coverage in the snapshot (computed): datatypes recorded for 1,700 datasets, task codes for 1,517, any diagnosis code for 231, participant rows for 1,317; the plan counts 146 datasets with a clinical diagnosis in `bids_participants` — [benchmarks/recall/work/snapshot.jsonl](../../benchmarks/recall/work/snapshot.jsonl), [crawlers/openneuro_metadata_plan.md:17](../../crawlers/openneuro_metadata_plan.md)
- Modality is "recorded reliably (1,701 of 1,722 datasets)" — [benchmarks/recall/queries.yaml:14-16](../../benchmarks/recall/queries.yaml)
- Database size: 3.7 GB on disk, about 650 MB as compressed dump — [scripts/backup/README.md:10](../../scripts/backup/README.md)
- Usage scale: 21 distinct user-log questions were found worth adding to the benchmark for June–October 2026; a daily limit of 20 messages per user applies — [benchmarks/recall/queries.yaml:26-31](../../benchmarks/recall/queries.yaml), [backend/routers/query.py:44](../../backend/routers/query.py)

### Inferences
- At about 1,700 documents of about 1.4 kB each, the whole text corpus is a few megabytes. Brute-force scoring of every dataset (dense or lexical) is feasible per query; an approximate vector index is not needed at this size. The repository's own embedding script confirms that all datasets embed in about 15 minutes on a laptop CPU.
- The scarce resource is descriptive text and structured clinical labels, not compute: only about 13% of datasets carry any diagnosis code, which is why every diagnosis filter is paired with a text fallback.

### Gaps
- The number of real user queries is not in the repository (the `user_queries` table lives in the production database, which was not accessed).
- Token-length statistics were not computed; only character counts.

## 8. Deployment constraints

### Takeaway
Production is a single Hetzner VPS running Docker Compose (nginx, frontend, one-worker FastAPI backend, PostgreSQL 16), with no GPU reserved and no ML libraries in the backend image. All model inference is done through external APIs (Google Gemini, Anthropic as fallback). A ~100 s Cloudflare request limit and an 80 s pipeline deadline bound latency; sending dataset metadata to an external model needs the owner's explicit approval.

### Cited Findings
- Compose services on Hetzner: nginx (TLS), certbot, frontend, backend, `postgres:16`; no `deploy.resources` GPU reservation and no ML service — [docker-compose-hetzner.yml:24-114](../../docker-compose-hetzner.yml)
- Backend image: `python:3.12-slim`, installs BIDS-SQL and the backend with pinned constraints, runs a single `uvicorn` process without `--workers` — [backend/Dockerfile:1-24](../../backend/Dockerfile)
- Backend dependencies: fastapi, google-genai, anthropic, rapidfuzz, pyyaml, sqlglot; `sentence-transformers` and `numpy` only as the optional `embeddings` extra — [backend/pyproject.toml:9-33](../../backend/pyproject.toml)
- Pinned versions include `google-genai==2.8.0`, `anthropic==0.109.1`, `RapidFuzz==3.14.5`, `sqlglot==30.11.0`, `SQLAlchemy==2.0.50`, `numpy==2.4.6`; a comment records that an unpinned rebuild in November 2026 broke the backend — [backend/constraints.txt:5-6, 21, 49, 78, 97, 107-108](../../backend/constraints.txt)
- External providers and key names: Google Gemini (`GEMINI_API_KEY` / `GOOGLE_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`, optional), GitHub OAuth for login — [.env.example:3-12, 21-27](../../.env.example), [LLM_preprocessor/llm_client.py:24-28](../../LLM_preprocessor/llm_client.py)
- Latency bounds: Cloudflare drops requests at about 100 s; whole LLM pipeline deadline `PIPELINE_DEADLINE_SECONDS = 80`; nginx `proxy_read_timeout 300s` for `/api/`, "because LLM calls can take ~30s" — [backend/services/text_to_sql.py:420-424](../../backend/services/text_to_sql.py), [nginx/bids-eye.conf:75-84](../../nginx/bids-eye.conf)
- Observed end-to-end time per question in benchmark runs: median 10–12 s, mean 15–17 s, max 55–100 s (section 6).
- The query cache is in process memory and assumes one worker; the comment names Redis or the database as the replacement if scaled — [backend/services/query_cache.py:13-17](../../backend/services/query_cache.py)
- Disk on the server was "94% full; 17 GB of it is Docker build cache" on 2026-11-13 — [crawlers/openneuro_metadata_plan.md:234](../../crawlers/openneuro_metadata_plan.md)
- Rate limit: 20 messages per user per day (admins exempt); login through GitHub SSO — [backend/routers/query.py:44-79](../../backend/routers/query.py)
- Data-sharing constraint: re-ranking and README profile extraction send dataset metadata to Gemini and are to stay off / not be run without explicit approval — [backend/services/rerank.py:29-30](../../backend/services/rerank.py), [benchmarks/recall/results/2026-11-13_local_candidate_deploy.md:85-88](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)
- Production code state: checkout `3f6dd94` with pre-existing uncommitted changes; schema migrations for `search_tsv` and README profiles not applied — [benchmarks/recall/results/2026-11-13_local_candidate_deploy.md:13-25](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)
- Database backup to a Hetzner Storage Box with BorgBackup was added in commit `8816f8f`; the deploy log found the backup timer "not-found" on the server — [scripts/backup/README.md:4-11](../../scripts/backup/README.md), [benchmarks/recall/results/2026-11-13_local_candidate_deploy.md:90](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)

### Inferences
- Any local model (embedding or cross-encoder) would have to run on CPU inside or next to the single backend container and would add PyTorch-class dependencies to an image that currently has none; index-time embedding is cheap at this corpus size, while query-time embedding adds a model load to a one-worker process.
- The latency budget is already dominated by two sequential LLM calls (10–17 s typical). An extra model step fits only if it runs in parallel or replaces a call; the re-ranker's 20 s limit sits on top of the 80 s pipeline deadline and inside Cloudflare's ~100 s.
- PostgreSQL 16 would accept the pgvector extension, but the stock `postgres:16` image does not ship it, so a vector column means changing the database image.

### Gaps
- Server hardware (CPU count, RAM, GPU) is not stated in any repository file. The compose file calls it a "Hetzner VPS"; no GPU is referenced anywhere. I did not use server access to check.
- Whether Cloudflare proxies all traffic is inferred from code comments only.

## 9. Known weaknesses noted in code, plans and benchmark write-ups

### Takeaway
The repository itself documents the main weaknesses: sparse structured labels, an incomplete task vocabulary, brittle intent routing for broad topics, fallback samples on provider failures, no measured ranking quality, and several features that are written but neither deployed nor benchmarked.

### Cited Findings
- Structured diagnosis rows are sparse: "most datasets about a disease have no structured diagnosis rows" — [backend/services/text_to_sql.py:253-255](../../backend/services/text_to_sql.py); 146 datasets with a clinical diagnosis out of 1,722 — [crawlers/openneuro_metadata_plan.md:17](../../crawlers/openneuro_metadata_plan.md)
- "Task codes are incomplete for broad research paradigms" — [RAG/text_terms.py:147-149](../../RAG/text_terms.py)
- The vocabulary files the same request in different places, so results depended on whether the user typed "tasks" ("decision making" → 45 tasks via a construct; "decision making task" → one code) — docstring of `_match_task_term`, [RAG/retriever.py:366-392](../../RAG/retriever.py)
- Fuzzy matching false positives that required guards: WRatio gives 85.5 to any two strings sharing one word ("down syndrome" / "west syndrome"); containment inside words ("phobia" in "agoraphobia"); "Parkinson's" matching an animal-model label — [RAG/retriever.py:157-183, 306-315](../../RAG/retriever.py)
- A bucket code made "Datasets with reward processing tasks" return all 1,719 datasets — [RAG/retriever.py:166-172](../../RAG/retriever.py)
- Vocabulary synonyms "were written to recognise user input, not to search documents: 'load', 'dat' and 'fad' are listed for Alzheimer's disease" — [RAG/text_terms.py:86-88](../../RAG/text_terms.py)
- The SQL model "violates its own instructions and emits task ILIKE when it can't find a canonical code"; hallucinated outer scan filters are stripped — [backend/services/sql_rewriter.py:472-480, 360-396](../../backend/services/sql_rewriter.py)
- Substring search weaknesses on production: "no stemming, no ranking, and it matches inside unrelated words ('aging' matches 'imaging')"; README matches are noisy ("bipolar channels", "Beck Depression Inventory") — [crawlers/openneuro_metadata_plan.md:177-182, 56-60](../../crawlers/openneuro_metadata_plan.md), [backend/services/schema_capabilities.py:106-110](../../backend/services/schema_capabilities.py)
- "Not yet using the new text: the description_search and vocabulary-miss paths still search name and description_text only" on production — [crawlers/openneuro_metadata_plan.md:333-337](../../crawlers/openneuro_metadata_plan.md)
- Intent routing regression found by the benchmark: "assessments related to memory" → `text_match('memory assessments')` (0 results); decision making resolved to one task code; "The task vocabulary/intent path needs repair before deployment" — [benchmarks/recall/results/2026-11-13_local_candidate_deploy.md:56-60](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)
- Fallback sample: when LLM providers fail or time out the user gets 200 datasets ordered by name; 4 of 35 baseline questions and 1 of 35 candidate questions ended that way — [backend/services/text_to_sql.py:430-443](../../backend/services/text_to_sql.py), scored results in section 6
- Self-correction was needed on 7 of 35 baseline questions and 1 of 35 candidate questions (computed from the `self_corrected` field) — result JSON files in [benchmarks/recall/results/](../../benchmarks/recall/results/)
- Questions with 0% recall in the latest full run: qMRI ageing, newborn, depression EEG, music, memory (memory fixed in the later subset run) — section 6
- Ground truth is LLM-judged, "not yet reviewed by a human"; pool recall is "an upper bound if the pool misses relevant datasets" — [benchmarks/recall/ground_truth.json](../../benchmarks/recall/ground_truth.json), [benchmarks/recall/queries.yaml:18-21](../../benchmarks/recall/queries.yaml)
- Institutions column was empty on production at plan time and hidden from the prompt until backfilled — [crawlers/openneuro_metadata_plan.md:16, 329-330](../../crawlers/openneuro_metadata_plan.md)
- The name-field resolver scored 0 of 5 on the resolver benchmark (all unresolved) — [benchmarks/results/rag_metrics.json](../../benchmarks/results/rag_metrics.json)
- Documentation drift: fallback model named Sonnet in docstring and `.env.example`, Haiku in code; `_WEIGHT_BOOST` comment examples use 15, value is 8; root `README.md` does not mention full-text search, profiles, re-ranking or the recall benchmark — [LLM_preprocessor/llm_client.py:10-11, 55](../../LLM_preprocessor/llm_client.py), [RAG/retriever.py:191-196](../../RAG/retriever.py), [README.md:61-90](../../README.md)
- No `TODO` / `FIXME` markers exist in the search code (grep over `backend`, `LLM_preprocessor`, `RAG/retriever.py`, `RAG/text_terms.py`, `RAG/institution_index.py`, `benchmarks`, `scripts`).

### Inferences
- The recurring pattern is patching: each benchmark failure leads to a new word list, threshold or special case in the resolver (modality term list, filler words, scaffold words, context words, animal words, non-filtering codes). This is precise but grows without a fallback that handles unseen phrasing semantically.
- The system is a boolean filter first and a ranker second. Recall failures (0-result or 5-result answers on broad topics) are filter failures that no later ranking stage can repair.
- The text-rank wiring gap (section 3) and the never-benchmarked re-ranker mean that, as far as recorded evidence goes, ranking quality beyond "code score, then subject count" is unverified.

### Gaps
- No user-facing quality signal (clicks, feedback, reformulations) is collected in the code that was read; `UserQuery` stores only login and question — [backend/routers/query.py:318-323](../../backend/routers/query.py)

## 10. Direction of recent work (git log and uncommitted changes)

### Takeaway
Work since early November 2026 moved from hardening the text-to-SQL pipeline toward classic IR components: a judged recall benchmark, stricter vocabulary matching, full-text search with ranking, LLM README profiles, LLM re-ranking and exact institution filters. The uncommitted work repairs broad-task recall and enlarges the benchmark from 35 to 167 questions with graded relevance and embedding-assisted pooling.

### Cited Findings
- Most recent 14 commits, newest first: `16ac572` institution names → exact institution filters; `cebd969` full-text search, LLM README profiles and LLM re-ranking; `78c27a4` match "Max Planck Institute in Leipzig"; `61f54ac` record code label and database in recall results; `dcc7991` log rotation on Hetzner; `dc532ef` institution names by exact token matching; `b4f4d9e` never resolve to the `entities_and_processing_keys` bucket; `b0a4c06` record recall baseline of production (3bd18c0); `8816f8f` off-site backup; `08e3542` resolve to no code rather than a wrong one in fuzzy matching; `c0e8be5` add recall benchmark with judged ground truth; `3bd18c0` pin dependencies, size and age filters reach the SQL; `0cc0294` stop the resolver mixing unrelated concepts; `6d43ce2` OpenNeuro metadata columns, deprecated tag, capability-aware prompt — `git log --oneline -40` in the repository root
- Earlier history: relevance ranking by scored-codes CTE (`21738b5`), pagination with cached SQL (`7591285`), removal of a Modal pipeline and move of few-shot examples into the backend (`478e896`), audit of 244 few-shot examples (`3f6dd94`), GitHub SSO and rate limiting (`96d0dcf`) — same command
- Uncommitted (`git diff --stat`): 12 files, 3,055 insertions, 110 deletions; 2,577 of the insertions are `benchmarks/recall/queries.yaml` — `git diff --stat` in the repository root
- Uncommitted search changes: intent prompt paragraph for broad paradigms; task `EXISTS` paired with a loose text fallback; `_match_task_term` / `_task_core` in the resolver; stricter fuzzy construct matching (cutoff 88 and word alignment instead of 80); own-connection document-frequency lookup for `loose` terms; re-ranker default off — `git diff` of [LLM_preprocessor/preprocess.py](../../LLM_preprocessor/preprocess.py), [RAG/retriever.py](../../RAG/retriever.py), [RAG/text_terms.py](../../RAG/text_terms.py), [backend/services/text_search.py](../../backend/services/text_search.py), [backend/services/rerank.py](../../backend/services/rerank.py)
- Untracked: `benchmarks/recall/embed_datasets.py`, four result files of 2026-11-13, `benchmarks/recall/work/` — `git status --short`
- Test suite size (computed): 109 test functions across 9 files, of which 29 in `test_text_search.py`, 18 in `test_institution_index.py`, 15 in `test_retriever_precision.py`, 7 in `test_rerank.py`; the deploy log reports 114 passed locally with the API-flow and re-ranker tests excluded — [backend/tests/](../../backend/tests/), [2026-11-13_local_candidate_deploy.md:68-71](../../benchmarks/recall/results/2026-11-13_local_candidate_deploy.md)

### Inferences
- The benchmark is being modelled on dataset-search literature (bioCADDIE 2016 question form and graded relevance, DataFinder-style needs from paper abstracts, ACORDAR 2.0 pooling with a dense retriever), which suggests the owner intends to compare against published dataset-retrieval practice.
- A general-purpose dense model (bge-base-en-v1.5) has entered the repository only as a pooling aid; using it for retrieval would be the natural next experiment and the pooled ground truth is being prepared so that it would not be biased against such a retriever.

### Gaps
- The working tree changes while being read; the uncommitted state described here is a snapshot of about 16:10–16:30 on 2026-11-13 and may already differ.
- Branches other than `main` (e.g. `openneuro-metadata-deprecated-tag` named in the plan) were not inspected, as instructed not to switch branches.
