# BIDS-Eye handoff: state on 2026-12-02, evening

For Paul, and for any Claude session, picking the work up on another machine.
Written from GitHub, the Claude memory notes of all sessions on the sending machine, the
git state of every branch and worktree there, and the server's deploy log (read only),
all on 2026-12-02 around 19:30 UTC. It replaces the handoff of 2026-11-30 (PR #84, never
merged). No server addresses or commands are in this file (public repository, pre-commit
hook). They are in the private archive described in [section 10](#10-moving-to-another-machine).

## 1. Where things stand

- **`main`** holds everything merged up to PR #147. The backend suite passes on it (about
  2,650 passed with Postgres), ruff and mypy are clean.
- **Live backend and crawler image are `afe9b85`** (deployed 2026-12-02 23:41 UTC, with
  #144 and #149); frontend is `642efce` (12:15 UTC). The database is at Alembic revision
  **0010** (`bids_sidecar_values`, filled once: 149,192 rows), the same as `main`: no
  migration waits.
- **Nothing is lost on the sending machine.** Every worktree and local branch was compared
  with GitHub (by author date and name, not by hash, because of the history rewrites).
  Work that existed only there is now on GitHub: the main checkout's uncommitted edits
  became #145, #146 and #147 (merged), one unpushed commit became #148, and the
  uncommitted work in progress became snapshot branches (section 4).
- **LLM providers:** Gemini answered again on 2026-12-02 (the few-shot study and the
  trials of #142/#143 ran with gemini-2.5-flash). Anthropic was not re-checked since it
  refused for billing on 2026-11-27.
- **Server flags (from the notes):** uncertain tier, paper search, exact word-form search
  and interpretation cache on; re-ranker off on purpose (it sends dataset text to an
  external model and needs Paul's OK); `SQL_EXAMPLES` unset, so the SQL model gets no
  example queries (#143). Model choice, timeouts and fallbacks live in
  `backend/llm/llm_config.yaml`; the old `GEMINI_*` variables in the server's `.env` do
  nothing (#145 removed the warning about them).
- **Backups:** production has no automated database backups yet, only hand-made dumps.
  Borg is installed on the server and waits for a storage box (`deploy/backup/`).

## 2. How a search works now

1. **Planner** (`backend/llm/preprocess/`): question → `QueryPlan`. `prompt_context.py`
   adds what the catalogue knows about the question's words (listed shorthands, stem
   collisions); `intent.py` calls the model (profile `intent`). Participant groups are
   criteria plus a quantifier (`some`/`all`/`none`); order and number of results are one
   field, `ordering`. Relation words ("X or related diseases") are not searched: the term
   widens to its vocabulary relatives (#136, #139).
2. **Vocabulary** (`backend/vocabulary/`): plan terms → codes, plus text fallbacks. Every
   word list and code table comes from `value_mappings.yaml`. Stem collisions are decided
   by `stem_collisions.yaml` (wins) and `word_form_pairs.json` (reviewed pairs); a pair
   nobody judged keeps matching by stem. Synonyms carry a type (#89, used since #95).
3. **Compiler** (`backend/services/translate/participant_query_compiler.py`): builds the
   SQL in code for about 80% of recorded questions, including ORDER BY, LIMIT and sidecar
   values (#114). What it declines goes to the **SQL model** (`text_to_sql.py`). The SQL
   model gets no example queries unless `SQL_EXAMPLES=true`: with gemini-2.5-flash they
   did not help (study in open PR #134, `benchmarks/demand/sql_examples/` on its
   branch). When on, they are chosen
   from the families the plan's fields show (`prompt/example_families.py`).
4. **Rewriter** (`sql_rewriter.py`): concept keys, catalogue value check, patient counts
   (read on the SQL tree), summary tables. The summary tables are always used and checked
   at startup (#129, #130, #133; `services/database_stats/`). The SQL repair fills the
   `{{COLS}}` placeholder before parsing (#137).
5. **Data access** (`backend/services/sources/`): one module per place the data is kept
   (dataset text, participants, file metadata, papers, search index, rows, sites,
   derivatives). Every condition our code writes is a sqlglot expression; column
   comparisons have names and one `compare_columns()`. The model's own text stays text.
   New SQL on a table goes into a `sources/` module, never into a field file.
6. **Reading generated SQL:** one reader. `services/sql_tree.py` (values, bounds, order
   keys), `services/fulltext/text_search.py` (`read_clauses`, `Clause`),
   `services/fulltext/tsquery.py`, and `services/asked.py` (what a condition asks: ages,
   sex, species, counts, field strengths). Chips, highlights, the uncertain tier and match
   reasons all read through these; no module-local regexes.
7. **Text search** (`services/fulltext/`): which texts are searched, at which weight, how a
   card names them and which are embedded is declared once in
   `backend/vocabulary/text_sources.py`; the crawler builds the search vectors' SQL from
   it. Questions and stored text are folded the same way (accents, apostrophes, #92);
   stored text keeps the stop words (#97). **Uncertain tier** (`services/uncertain/`),
   **evidence and match reasons** (`services/evidence/`, one base class per strength
   since #141: `ConfirmedEvidence`, `ProbableEvidence`; `services/results/`).
8. **Search** (`services/search.py`, `search_runner.py`): paging, relaxed re-run,
   self-correction, translation cache (`translation_cache` table, #90). Every search is
   logged anonymously in `query_log`; per-user search history is opt-in.
9. **LLM client** (`backend/llm/llm_client.py`): typed `LLMRequest`/`Usage` (#123); the
   provider adapters are in `backend/llm/llm_providers/` (#127).
10. **Sign-in** (`backend/security/`, `routers/auth.py`): settings are read from
    `config.settings.settings_obj`, checked once at startup (#146).

## 3. Not deployed yet

Merged after the live backend `67c7b39`:

| PR | What | Deploy note |
|---|---|---|
| #141 | Evidence: one base class per strength, `UncertainEvidence` gone | no behaviour change intended |
| #145 | No warning about the old `GEMINI_*` variables | none |
| #146 | Sign-in reads `settings_obj` instead of `app.state` | none; check sign-in after deploy |
| #147 | Gold file for the 40 paper needs | benchmark only, not in the image |

No migration. Each deploy resets the translation cache once (it keys on a hash of the
source). Before deploying, delete on the server every path deleted or renamed since the
live commit, and append the deploy to the server's deploy log. The deploy recipe, the
nginx bind-mount rule and the rollback tags are in the private notes.

## 4. Open pull requests and pushed branches

**Migration numbers clash.** `main` is at **0010** (`0010_sidecar_values`, from #149).
Two open PRs still add their own **0010** (#98 `0010_query_log_request`, #140
`0010_ror_names`) and #102 still adds **0008**. Renumber them to 0011, 0012, … with
`down_revision` pointing at the one before, or Alembic sees two heads.

| PR | Branch | What | State / what to do |
|---|---|---|---|
| #148 | `ror-name-cleaning` | clean scan-file site names before asking ROR | conflicts with #140 in `site_places.py`; merge after #140 |
| #140 | `local-ror-registry` | site names matched against a local copy of ROR | **migration 0010**; plan steps 3–5 open |
| #135 | `grammar-pairs` | words of one term searched close together ("auditory hallucinations") | benchmark owed |
| #134 | `sql-examples-ladder` | benchmark: how much the few-shot examples matter | result already used by #143 |
| #132 | `drop-precomputed-flags` | precomputed tables always used, startup check, renames | mostly landed through #129/#130/#133; check what is left, else close |
| #131 | `study-design-note` | `study_design` notes with real values | small |
| #128 | `schemas-split` | `routers/schemas.py` classes moved next to their builders | check against `main` |
| #121 | `gold-partial-classes` | gold: partial classes narrowed (Paul's rulings 2026-12-02) | gold change, Paul asked |
| #120 | `worker-db-error-from-cause` | `WorkerDbError.from_cause` replaces `_error` | no behaviour change |
| #116 | `prompt-structure` | rules of both prompts grouped by what they decide | stacked on #114/#112 (merged); benchmark owed |
| #111 | `count-words-rare-remainder` | drop a count word only when the rest is rare ("multiple scanners") | |
| #106 | `demand-baseline` | first demand baseline (live 3f65aee, replayed) | stale base; re-record on current `main` |
| #105 | `tool-config-pyproject` | ruff and mypy settings in a root `pyproject.toml` | |
| #102 | `irregular-forms` | "mice" finds "mouse" | **migration 0008**: renumber; benchmark owed |
| #101 | `capital-shorthands` | "ALL" as a shorthand; unknown shorthands searched by what they stand for | related to `disease-shorthands` below |
| #98 | `query-log-middleware` | `query_log` written by the request middleware, failed searches included | **migration 0010** |
| #93 | `drop-future-annotations` | drop `from __future__ import annotations` where unneeded | |
| #84 | `handoff-2026-11-30` | the previous handoff | superseded by this file: close |
| #14 | `remove-outdated-material` | removes unused material | stale; decide what still goes (list in section 7), redo or close |

**Branches without a PR** (pushed so nothing is lost; not finished work, tests not run
on the snapshots):

| Branch | What |
|---|---|
| `disease-shorthands` (`d6d945d`) | "List the diagnoses a shorthand stands for" (`diagnosis_shorthands.yaml`); check whether #101 covers it, then PR or drop |
| `search-unaccent-nostop` | an earlier take on accent folding and stop words; **superseded by #92 and #97**, kept for reference |
| `wip/local-ror-places-2026-11-30` | earlier offline ROR matching; **superseded by #140** |
| `wip/site-match-names-2026-11-30` | cards name the matched site ("at McConnell Brain Imaging Centre, McGill University, Montreal"); not on `main` yet |
| `wip/sidecar-values-table-2026-12-02` | snapshot of the sidecar-values session; **superseded by #149** |
| `wip/main-2026-12-02-handoff` | the main checkout's uncommitted state; its code is merged (#145–#147), only two plan drafts are new: `docs/plans/Precomputed tables plan.md` (done by #129–#133) and an older `Recording inventory plan.md` (the current one is on #144) |

## 5. Benchmark pipeline: decided design and next steps

Paul's goal (2026-11-29): one benchmarking pipeline instead of one-off sessions that test
one part of the search at a time. Components to cover: the field regexes and patterns,
keyword and term recognition, word stems (stem collisions), word pairs (phrases),
synonyms and short forms, clause separation and negation, the `QueryPlan`, and the whole
text-to-SQL path.

**Decided:**

1. **Fixed facts are tests, not benchmarks.** "7T" matches, "17T" does not; "ageing" must
   not find "age". They go into `backend/tests` as parametrized cases. **Every finding of
   a session becomes a test case**, so it is not lost and nobody tests it by hand again.
2. **Known errors are `xfail(strict=True)`.** A fix turns the case into an XPASS and the
   run red, so the marker cannot be forgotten. Each case's `reason=` says which positive
   test replaces it.
3. **Scores are pytest tests marked `bench`** (and `llm` when a model is called).
   `pytest -m bench` collects every benchmark, `-m "bench and not llm"` the cheap ones
   for CI. No decorators in production code.
4. **Regression check per item, not per mean.** The baseline stores each item's result; a
   run fails when items that passed now fail, and lists them. Improvements never fail;
   the baseline is updated on purpose in the same commit.
5. **Splits by a hash of the item id** (dev / validation / test). Adding items never moves
   old ones. The test split runs only behind an explicit flag, and that run is logged.
6. **One record format** (`benchmarks/tracking/`): run records in
   `benchmarks/runs/runs.jsonl` (append-only, tracked in git), item rows in
   `items/<run_id>.jsonl`. Watch the size of demand item files.
7. **Old result files are not converted.**

**Done:** `bench`/`llm` markers, the `record` fixture, word forms (six baselines), the
demand gold scored as a bench run and the vocabulary test set (#87: 503 judged terms);
the `demand.sql_examples` component waits in #134. Gold gained the "X or related diseases" set
(#139) and the 40 paper needs (`benchmarks/demand/gold/paper_needs/needs.yaml`, #147;
the questions are `qr_pmc*` in `demand_queries.yaml`; nothing scores them yet).

**Next steps, in order:**

1. **Record a demand baseline on current `main`** (#106 recorded one on the old live
   3f65aee), then use it for #102, #111, #116, #135 before they merge or deploy.
2. Score the paper needs (`paper_needs/needs.yaml`): each known item must come out
   relevant or partially relevant.
3. Keep turning findings into tests: the "Known errors" in section 7, the open items in
   the private live-search to-do file, the clause pilot's failures.
4. **Word forms:** Paul's blind labels cover p000–p189; p190–p266 are still open. Never
   show Paul the model's answers or `label_set.json` before he is done labelling.
5. **Recall:** give `benchmarks/recall/eval_recall.py` the run record.
6. Components without a gold set: field patterns and clause separation.
7. **CI:** run `bench and not llm` on every PR.
8. **Human review of gold data, at least the test splits.** Most gold sets were written or
   judged by an LLM and never read by a person.

## 6. Open work outside the benchmarks

- **Recording inventory** (`docs/plans/Recording inventory plan.md`): recording
  lengths and settings per participant, combined with diagnosis and age. It started from
  [this EEGLAB list question about dense-sampling EEG](https://sccn.ucsd.edu/pipermail/eeglablist/2026/019172.html)
  (long recordings per person): the data can answer it, the live search could not. Step 1
  (#144, recording settings from the BIDS schema) and the sidecar values table (#149) are
  merged and live; step 2 (per-participant recordings, median participant, hours summed
  across sessions) and step 3 (fMRI run lengths from MRIQC) are open.
- **ROR institution matching** (#140, #148): local ROR copy; 975 of 1,575 site pairs
  matched; plan steps 3–5 open.
- **Embeddings (#103, a sketch):** title and README profile can be embedded
  (`backend/services/indexing/text_embeddings.py`, `ingest/backfill/embed_texts.py`).
  Never run with a real model. Next: run it on the server, measure what it finds that the
  full-text search misses, and choose the production embedder.
- **Text sources, follow-ups:** the SQL prompt still describes `search_tsv` as "name,
  description, study fields and README" (it also holds the LLM's texts). Scoring counts a
  match in an LLM-written text as the dataset authors' statement.
- **Query shape:** after #142/#143, qp05 ("EPI" with sessions) is blocked by the shape of
  the query, not by the vocabulary.
- **Crawler:** some S3 exports have no `dataset_description.json` (ds004560); they should
  fall back to the GraphQL indexer. About 285 datasets wait for the catch-up crawl.
- **Read-only database role for generated SQL:** generated SQL runs as a superuser; the
  `bids_*` allowlist in `query_guard.py` is live. A SELECT-only role needs a server step
  with Paul's OK.
- **Plan repairs:** "plan repaired:" log lines (#86); Paul: no extra LLM calls, so no
  retry loop.
- **Phrases:** 1,530 multi-word term candidates wait for Paul's labels
  (`benchmarks/phrases/phrase_review.html`).
- **Live searches:** a private, git-ignored to-do file lists every imperfect real search
  from 2026-11-15..20 with the expected datasets. Searches people typed never go into the
  repository.
- **lottery.bidseye.xyz:** the DNS record still points at the server; delete it.
- **GitHub:** about 70 closed PRs still reference commits from before the history
  rewrites (old author email). Only GitHub Support can purge them.

## 7. To-do list

### Search quality, in order of gain per effort

1. **Per-request fixes for the biggest gold losses**: qp07 isolated words, qf13 natural
   images, qf07, qf12. One request at a time, not new query families.
2. **Plan fields for what has no field yet:** stimulus content, same-session pairing,
   file presence, phenotype measures, "datasets like dataset X".
3. **Keep alternatives; no datatype+suffix OR:** a rare own phrase drops the validated
   alternatives too (qf03); `(datatype='anatomical_mri' OR suffix='mp2rage')` is empty
   when negated (qf27); "CT" resolves to PET through the PET-CT synonyms (qf40).
4. **Concept alternatives instead of synonyms:** misses come from narrower instances
   (oddball/P300 for ERP, fear conditioning, Gabor), not synonyms.
5. **Uncertain-tier evidence:** keep the `:AB` scope when a diagnosis or task is promoted
   from README or paper text.
6. **Measurement protocol:** 3 uncached runs per variant, per-request means, a paired
   sign-flip test, a lockbox of new requests from `query_log`.
7. **Hard/soft rule in the plan:** a preference field that never becomes WHERE.
8. **relevance_score:** one count per term, not a sum over all matched codes.
9. **Concept-to-task lists:** language without gambling/delay-discounting/food-choice;
   BCI with oddball and P300; emotion recognition is not emotion induction.
10. **Vocabulary lookup:** retrieve top k, then choose with a "none" option, instead of the
    WRatio partial match ("task-based" → a release-from-suppression task, qf29).
11. **Later:** vote over several plan samples, per-criterion LLM check of soft criteria,
    fitted ordering score, re-ranker on.

### Code quality, from the evidence-package review

- The "stemmed vector @@ query AND exact vector @@ guard" SQL is written twice by hand
  (`ProbablePaperOnlyEvidence.sql`, `WeakenedSearch.sql`), unescaped: one helper in
  `fulltext/`.
- `DEFAULT_SCORES` could be a property of `Strength`.
- `ConfirmedByDefaultEvidence` is two kinds in one class.

### PR #14: what it would still delete (Paul decides)

- the May benchmarks `benchmarks/eval_rag.py`, `eval_pipeline.py`, `run_query_eval.py`,
  `benchmarks/ground_truth/`, `benchmarks/results/`;
- `ingest/openneuro-crawler/crawl_job.sh`, `fetch_accessions.py`, `ingest/scan_crawl_errors.py`;
- `backend/vocabulary/tools/auto_map_unmapped.py`, `patch_metadata_index.py`.

### Known errors, not changed

- Vocabulary: "type 2 diabetes" → type 1, "pain" → fibromyalgia, "palsy" → Parkinson's
  (strict xfails).
- "at least 60 female participants" is sometimes a count of women, sometimes the subject count.
- Postgres runs with default memory settings.
- 278 public OpenNeuro datasets are missing from the catalogue.
- The gold labels were judged by LLMs; no person has read them.
- `stem_collisions.yaml`, entry `hand`: `handeness` is misspelt (no effect).

## 8. How to measure and test a change

- **Free replay** (no model calls; compiler, rewriter, text search and tier changes):
  `benchmarks/demand/replay_run.py --recording <recording.json>`. Recordings come from
  `benchmarks/demand/record_run.py` and are kept privately (section 10). Score and log the
  result with `python -m pytest benchmarks/demand --bench --demand-run <result.json> --record`
  (`benchmarks/demand/gold/README.md`).
- **Gold run** (about 140 model calls): `benchmarks/recall/eval_recall.py run`, then
  `score … --truth benchmarks/demand/gold/requests_truth.json --held-out-file <empty file>`.
  It runs on the server against the live database, with the candidate code mounted.
- **Ordering gold:** `eval_recall.py run --queries benchmarks/demand/gold/ordering/requests.yaml
  --split all`, then `benchmarks/demand/gold/ordering/score_ordering.py <run.json>`.
- **Word forms:** `benchmarks/word_forms/questions/run.py --evidence
  benchmarks/word_forms/questions/evidence.json` (offline; `--model` needs a provider).
- **Chip snapshot**: `UPDATE_CHIP_SNAPSHOT=1 python -m pytest
  tests/services/results/test_chip_snapshot.py`. It reads every `benchmarks/**/*.json`,
  so write it **only in a clean checkout or worktree**.
- **Tests:** CI runs ruff, mypy, the backend suite, the frontend checks, gitleaks,
  Semgrep and Trivy. Locally, install as CI does, into a Python 3.12 environment:
  ```bash
  git submodule update --init BIDS-SQL
  export PIP_CONSTRAINT=$PWD/constraints.txt
  pip install -r BIDS-SQL/requirements.txt
  pip install -e BIDS-SQL -e backend/vocabulary -e backend/llm -e "backend[test]"
  export METADATA_DB_HOST=localhost METADATA_DB_PORT=5432 METADATA_DB_USER=ci \
    METADATA_DB_PASSWORD=ci METADATA_DB_NAME=ci \
    SESSION_SECRET=ci-only-not-a-secret-ci-only-not-a-secret GITHUB_CLIENT_ID=ci \
    GITHUB_CLIENT_SECRET=ci-only-not-a-secret ALLOW_ANY_GITHUB_USER=true
  docker run -d --rm --name bidseye-test-pg -e POSTGRES_PASSWORD=test \
    -p 127.0.0.1:55439:5432 postgres:16
  export BIDSEYE_TEST_PG_DSN=postgresql+asyncpg://postgres:test@127.0.0.1:55439/postgres
  (cd backend && python -m pytest -q -p no:cacheprovider tests)
  ruff check backend && mypy
  ```
  Run the suite twice before pushing: a few async tests depend on order.
- **In a git worktree:** run `git submodule update --init BIDS-SQL` first (without it
  about 90 test files fail to collect), and put the worktree first on `PYTHONPATH`:
  `<wt>/BIDS-SQL:<wt>/backend:<wt>/backend/vocabulary:<wt>/backend/llm`.
- **Benchmark tracking tests:** `python -m pytest benchmarks/tracking`; the database test
  needs `BIDSEYE_TEST_PG_DSN`.

## 9. Working rules Paul has set

- **Labels first:** an uploader label on OpenNeuro decides; README text is only the fallback.
- **Every venue of matching:** each criterion matches through every venue that fits
  (recorded fields and ranges, metadata, text, semantic), and the card says which one matched.
- **Backend twins:** every frontend guard gets a matching backend check.
- **Vocabulary not in code:** word lists and code tables come from `value_mappings.yaml`,
  one place per decision. Short forms are synonyms there, never shortening rules in code;
  abbreviations are matched through curated listings, not interpreted by the model.
- **Explicit defaults:** a natural assumption (species = human) becomes a named default a
  label overrides, and only where the NULLs are measured to be uniform.
- **No SQL in chips:** chips never show SQL; unknown conditions are named in words.
- **One SQL reader; data access by source:** see section 2, points 5 and 6.
- **Code structure:** `backend/main.py` stays thin; related constants go into one enum;
  own exception types without a common base class, callers catch only those; evidence
  classes are named `<Strength><how it matched>Evidence`.
- **No extra LLM calls** for repairs or retries.
- **Plain writing:** short plain sentences, concrete examples, little jargon.
- **Comments:** fix the unclear word, keep the comment's length; explain in the reply.
- **Schema changes only through Alembic revisions** (`backend/migrations/`); no DDL
  elsewhere. Each deploy runs `alembic upgrade head`.
- **Measure, then deploy promptly:** measure first, deploy when Paul asks. Deploy from a
  commit (`git archive`), never from a working tree. Tag a rollback image, ship a
  migration together with its backend, and append the deploy to the server's deploy log.
- **Ask first:** database writes, migrations, server changes and anything that sends
  dataset text to an external model need Paul's explicit OK in the conversation.
- **No personal or server data in tracked files:** no home paths, no owner login, noreply
  author email only (the pre-commit hook checks). Results, logs, reports with server
  details, research notes, recordings and visitors' searches stay untracked.
- **Parallel sessions:** several Claude sessions run at once. Each works in its own git
  worktree on its own branch and opens a PR; nobody switches the branch of a shared
  checkout, stages another session's files, or runs `git checkout -- .`, `reset --hard`
  or `stash` there. Run the session list before touching a shared checkout.
- **Gold files:** change and commit gold answers only when Paul asks.
- **Findings become tests** (section 5).

## 10. Moving to another machine

Everything that is code is on GitHub (`main` plus the branches in section 4). Clone it,
then:

```bash
gh repo clone BIDS-Eye && cd BIDS-Eye
git submodule update --init && git config core.hooksPath .githooks
git config user.email <your GitHub noreply address>
```

The repository's hooks are tracked (`.githooks/`, pre-commit and pre-push).

**Only on the sending machine, packed in a private archive**
(`~/bids-eye-handoff-2026-12-02.tgz`; its `README.txt` says how to unpack). It contains
server details, private benchmark results and old snapshots that hold private reports, so
keep it private and never push from it:

| What | In the archive |
|---|---|
| Claude memory notes of all sessions (server access and deploy history, Paul's rules, what each session left open) | `claude-memory/` |
| Private and ignored files of the main checkout: benchmark results (demand, recall, easy, OpenNeuro facets), research notes, reports | `untracked/` |
| Local-only snapshot branches `wip/main-2026-11-27-*` and `wip/main-2026-12-02-before-642efce` | `local-only-branches.bundle` |

The older archives (`~/bids-eye-handoff-2026-11-28.tgz`, `-2026-11-30.tgz`) hold every
old local branch and the 2026-11-14 commit map. Not in any archive: the SSH key and SSH
config entry for the server, the local `.env` files, and the commit map of the
2026-11-28 rewrite. Copy those by hand.

**Do not push the old local branches.** The sending machine's branches from before the
2026-11-28 rewrite still hold the text the rewrite removed (home paths, owner login).
Branches such as `derivative-query-family`, `promote-query-families` and the local
`remove-outdated-material` look hundreds of commits apart from GitHub for that reason
only; their work is on GitHub under new hashes.

**For Claude on the new machine:** put the memory notes where Claude Code keeps a
project's memory (`~/.claude/projects/<repository path with / replaced by ->/memory/`).
`MEMORY.md` is the index. Notes name worktree paths of the sending machine; the branches
they name are on GitHub unless this file says otherwise. Hashes in notes written before
2026-11-28 evening are old ones.
