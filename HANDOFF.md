# BIDS-Eye handoff: state on 2026-11-30, evening

For Paul, and for any Claude session, picking the work up on another machine.
Written from GitHub, the Claude memory notes of all sessions on the sending machine, the
git state of every branch and worktree there, and the server's deploy log (read only),
all on 2026-11-30 around 21:00 UTC. It replaces the handoff of 2026-11-28 and the first
version of this one (written at 11:30 UTC the same day). No server addresses or commands
are in this file (public repository, pre-commit hook). They are in the private archive
described in [section 10](#10-moving-to-another-machine).

## 1. Where things stand

- **`main` (`1aaeb12`)** holds everything merged up to PR #103. The backend suite passes on
  it (about 2,590 passed with Postgres), ruff and mypy are clean.
- **Live is `3f65aee`** (backend, deployed 2026-11-30 16:04 UTC; frontend from `71e2c79`,
  15:55 UTC; crawler image rebuilt 16:40 UTC with the constraints of #100). Database at
  Alembic revision **0005**. `main` is at **0009**: four migrations wait (section 3).
- **Nothing is lost on the sending machine.** Every local branch and worktree was compared
  with GitHub by patch, not by hash. Work that existed only there is now on GitHub:
  two branches and three snapshots of uncommitted work (section 4, "Pushed for the
  move"). The rest is either on GitHub already or old history before a rewrite, which
  stays in the private archive (section 10).
- **LLM providers:** on 2026-11-27 Gemini and Anthropic both refused for billing. Not
  re-checked. Without credit, a live search that is not in the interpretation cache
  fails at the planner, and no benchmark that calls a model can run.
- **Server flags (from the notes):** uncertain tier, paper search, exact word-form search
  and interpretation cache on; re-ranker off on purpose (it sends dataset text to an
  external model and needs Paul's OK). Model choice, timeouts and fallbacks live in
  `backend/llm/llm_config.yaml`.
- **Backups:** production has no automated database backups yet, only hand-made dumps.
  Borg is installed on the server and waits for a storage box (`deploy/backup/`).

## 2. How a search works now

1. **Planner** (`backend/llm/preprocess/`): question → `QueryPlan`. `prompt_context.py`
   adds what the catalogue knows about the question's words (listed shorthands, stem
   collisions); `intent.py` calls the model (profile `intent`). Participant groups are
   criteria plus a quantifier (`some`/`all`/`none`); order and number of results are one
   field, `ordering`.
2. **Vocabulary** (`backend/vocabulary/`): plan terms → codes, plus text fallbacks. Every
   word list and code table comes from `value_mappings.yaml`. Stem collisions are decided
   by `stem_collisions.yaml` (wins) and `word_form_pairs.json` (reviewed pairs); a pair
   nobody judged keeps matching by stem.
3. **Compiler** (`backend/services/translate/participant_query_compiler.py`): builds the
   SQL in code for about 80% of recorded questions, including ORDER BY and LIMIT. What it
   declines goes to the **SQL model** (`text_to_sql.py`), with few-shot examples chosen by
   the plan's fields (`prompt/example_families.py`).
4. **Rewriter** (`sql_rewriter.py`): concept keys, catalogue value check, patient counts
   (read on the SQL tree), summary tables.
5. **Data access** (`backend/services/sources/`): one module per place the data is kept
   (dataset text, participants, file metadata, papers, search index, rows, sites,
   derivatives). Every condition our code writes is a sqlglot expression (#71); column
   comparisons have names and one `compare_columns()` (#79). The model's own text stays
   text. New SQL on a table goes into a `sources/` module, never into a field file.
6. **Reading generated SQL:** one reader. `services/sql_tree.py` (values, bounds, order
   keys), `services/fulltext/text_search.py` (`read_clauses`, `Clause`),
   `services/fulltext/tsquery.py`, and `services/asked.py` (what a condition asks: ages,
   sex, species, counts, field strengths). Chips, highlights, the uncertain tier and match
   reasons all read through these; no module-local regexes.
7. **Text search** (`services/fulltext/`): which texts are searched, at which weight, how a
   card names them and which are embedded is declared once in
   `backend/vocabulary/text_sources.py` (#94, #99, #103); the crawler builds the search
   vectors' SQL from it. **Uncertain tier** (`services/uncertain/`),
   **evidence and match reasons** (`services/evidence/`, `services/results/`).
8. **Search** (`services/search.py`, `search_runner.py`): paging, relaxed re-run,
   self-correction, interpretation cache. Every search is logged anonymously in
   `query_log`; per-user search history is opt-in.

## 3. Not deployed yet

Merged after the live backend `3f65aee`, in merge order:

| PR | What | Deploy note |
|---|---|---|
| #92 | One text folding for questions and stored text (accents, apostrophes) | **migration 0006** (`bidseye_english`/`bidseye_simple` configurations, regenerates the search vectors); then `post_crawl.py --all --only word_forms` |
| #99 | Search scopes and card wording from the text sources | **cards read differently:** "named in the title, labels, description or README summary" instead of "title or description" |
| #95 | Matching uses the synonym types (#89) | behaviour change; not benchmarked |
| #97 | Stored text keeps the stop words ("Down syndrome" keeps "down") | **migration 0007** (regenerates the search vectors again) |
| #100, #104 | Crawler image: every pip call constrained; sqlglot installed | crawler image only; #100's part is already rebuilt |
| #90 | The translation cache named for what it is; one module per app table | **migration 0008** (renames `query_interpretations` to `translation_cache`) |
| #103 | Embeddings of dataset texts (sketch, not used by the search) | **migration 0009** (new table `bids_text_embeddings`); no behaviour change |

Each deploy resets the interpretation cache once (it keys on a hash of the source). Before
deploying, delete on the server every path deleted or renamed since the live commit, then
run `alembic upgrade head` in a one-off container of the new image (the backend refuses
to start below the newest revision). The notes say an automated session's
`alembic upgrade head` on production was blocked by the permission classifier: plan for
Paul to approve or run it. Benchmark #92, #95 and #97 (word forms, demand gold) before
deploying them. The deploy recipe, the nginx bind-mount rule and the rollback tags are in
the private notes.

## 4. Open pull requests and pushed branches

| PR | Branch | What | State / what to do |
|---|---|---|---|
| #105 | `tool-config-pyproject` | ruff and mypy settings in a root `pyproject.toml` | mergeable |
| #102 | `irregular-forms` | "mice" finds "mouse" | **migration numbered 0008, taken by #90**: renumber to 0010 (`down_revision` 0009), benchmark owed |
| #101 | `capital-shorthands` | "ALL" as a shorthand; unknown shorthands searched by what they stand for | check against `main` |
| #98 | `query-log-middleware` | `query_log` written by the request middleware, failed searches included | **migration numbered 0007, taken by #97**: renumber |
| #93 | `drop-future-annotations` | drop `from __future__ import annotations` where unneeded | mergeable |
| #84 | `handoff-2026-11-30` | this handoff | merge it |
| #14 | `remove-outdated-material` | removes unused material | stale; decide what still goes (list in section 7), redo or close |

Two open PRs (#102, #98) and one pushed snapshot (`wip/local-ror-places-2026-11-30`) add a
migration with a number `main` already has. Whichever merges next takes 0010, the next
0011, each pointing `down_revision` at the one before. Otherwise Alembic sees two heads.

**Pushed for the move** (existed only on the sending machine; no PR yet):

| Branch | What |
|---|---|
| `disease-shorthands` (`d6d945d`) | "List the diagnoses a shorthand stands for": a committed commit on `a32d1a8`, related to #101; check whether #101 already covers it, then PR or drop |
| `search-unaccent-nostop` (`df8861c`) | an earlier take on accent folding and stop words (migration 0006 `bids_english`); **superseded by #92 and #97**, kept for reference |
| `wip/local-ror-places-2026-11-30` | uncommitted work of the ROR places session: match site names to the Research Organization Registry offline (`ror_registry.py`, `site_aliases.yaml`, migration `0008_ror_names`, needs renumbering) |
| `wip/site-match-names-2026-11-30` | uncommitted work of the site names session: cards name the matched site ("at McConnell Brain Imaging Centre, McGill University, Montreal") |
| `wip/main-2026-11-30` | one `.gitignore` line: reference books as PDF stay local |

The `wip/` branches are snapshots, not finished work: their sessions were still running
when they were taken, and the tests were not run on them. Continue each on a new branch
from it.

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
   test replaces it ("wrong code absent" also passes when the term resolves to nothing).
3. **Scores are pytest tests marked `bench`** (and `llm` when a model is called). The
   marker is the registry: `pytest -m bench` collects every benchmark,
   `-m "bench and not llm"` the cheap ones for CI. No decorators in production code.
4. **Regression check per item, not per mean.** The baseline stores each item's result; a
   run fails when items that passed now fail, and lists them. A tolerance on the mean
   would fail on small sets (one item = 2 points of 50) and hide real drops on large
   ones. Improvements never fail; the baseline is updated on purpose in the same commit.
5. **Splits by a hash of the item id** (dev / validation / test). Adding items never moves
   old ones. Routine runs score validation; the test split runs only behind an explicit
   flag, and that run is logged. Existing held-out lists (`benchmarks/recall/held_out_questions.txt`,
   `benchmarks/demand/held_out_ids.txt`) stay as they are.
6. **One record format** (PR #83, `benchmarks/tracking/`):
   - run record: `run_id`, `schema_version`, component; commit, `dirty`, changed files,
     diff hash; gold file hash and split; database (Alembic revision, dataset count, last
     `files_indexed_at`, fingerprint of every dataset's accession and snapshot); model
     (live or replayed, model, prompt version, recording path and hash); switches;
     metrics; item counts.
   - item rows: `{id, ok, result, expected, score}`; `score` for partial results.
   - `benchmarks/runs/runs.jsonl` append-only; items in `items/<run_id>.jsonl`.
7. **Old result files are not converted.** If the history is wanted, a one-off importer
   for recall/demand is enough (commit from the file name).

**Decided (Paul, 2026-11-30):** benchmark runs go into git: `runs.jsonl` and `items/`
are tracked. Watch the size of demand item files with SQL (several MB each).

**Done (#83):** the `bench` and `llm` markers (skipped unless `--bench` / `--llm`), the
`record` fixture that compares each item with the last logged run, word forms as the first
user (six baselines), and the demand gold scored as a bench run
(`benchmarks/demand/test_bench_demand.py`). There is **no demand baseline yet**.

**Next steps, in order:**

1. Keep turning findings into tests (#80 started this): candidates are the "Known errors" in
   section 7, the open items in the private live-search to-do file (re-check each on the
   current pipeline first), and the clause pilot's failures (`backend/tests/services/translate/test_plan_logic.py`
   already pins three as strict xfails).
2. **Record the first demand baseline** from a clean checkout (`--record`), then use it
   for #92, #95, #97 and #102 before they are deployed.
3. **Word forms:** the model step as an `llm` run replayed from a recording. Paul's blind
   labels cover p000–p189; p190–p266 are still open. Never show Paul the model's answers
   or `label_set.json` before he is done labelling.
4. **Recall:** give `benchmarks/recall/eval_recall.py` the run record (database state and
   recording hash). Recorded model answers (`replay_run.py`) make most code changes
   measurable without model calls.
5. **Then the components that have no gold set yet:** field patterns (scanner, sex, age
   regexes against real README sentences) and clause separation (`benchmarks/clauses/pilot/`
   is a draft without human review).
6. **CI:** run `bench and not llm` on every PR.
7. **Human review of gold data, at least the test splits.** Most gold sets were written or
   judged by an LLM and never read by a person, so a tracked score shows change relative
   to that gold, not correctness. The stem-split review page is the model for a review
   page.

## 6. Open work outside the benchmarks

- **Embeddings (#103, a sketch):** the title and the LLM's README profile can be embedded
  (`backend/services/indexing/text_embeddings.py`, `ingest/backfill/embed_texts.py embed`,
  then `query "…"`). Never run with a real model. Next: run it on the server, measure what
  it finds that the full-text search misses (demand gold), and choose the production
  embedder: a local model (the backend image has none; sentence-transformers is the
  unused `[embeddings]` extra, so the vocabulary retriever's BioLORD fallback is off live
  too) or an embedding API. Later: LLM-written sentences per facet (population, task,
  method), each embedded on its own.
- **Text sources, follow-ups (#99):** the SQL prompt still describes `search_tsv` as "name,
  description, study fields and README" (it also holds the LLM's texts); changing it
  needs a benchmark. Scoring counts a match in an LLM-written text as the dataset
  authors' statement (`TEXT_FROM_DATASET`). The cards name every text a match *could*
  have come from; naming the one it did would need one search per weight.
- **Crawler:** some S3 exports have no `dataset_description.json` (ds004560); they should
  fall back to the GraphQL indexer. About 285 datasets wait for the catch-up crawl.
- **Read-only database role for generated SQL:** generated SQL runs as a superuser; the
  `bids_*` allowlist in `query_guard.py` is live. A SELECT-only role (`SET LOCAL ROLE` in
  `apply_limits()`) needs a server step with Paul's OK.
- **Scanner:** the vocabulary's `scanner_model_name` entry names only one of the two
  sidecar keys (`ManufacturerModelName`, not the BIDS `ManufacturersModelName`). The
  code table `_SIDECAR_LABELS` is gone since #85 (labels come from the vocabulary).
- **One SQL reader, leftovers:** `uncertain/classify.py` still calls
  `cohort_count.parse_expanded` on SQL text; `text_search._dataset_alias` is a regex.
- **Phrases:** 1,530 multi-word term candidates wait for Paul's labels
  (`benchmarks/phrases/phrase_review.html`; labels term / boilerplate / not_term / unsure).
- **Negated scans and clauses:** the exclusion and "no need" prompt experiments were
  dropped (no measurable gain); see `benchmarks/clauses/pilot/README.md`. Before changing
  negated scans, rerun the live-log examples named in the private notes.
- **Live searches:** a private, git-ignored to-do file lists every imperfect real search
  from 2026-11-15..20 with the expected datasets (top item: handedness values). Searches
  people typed never go into the repository.
- **lottery.bidseye.xyz:** the DNS record still points at the server; delete it.
- **GitHub:** about 70 closed PRs still reference commits from before the history
  rewrites (old author email). Only GitHub Support can purge them.

## 7. To-do list

### Search quality, in order of gain per effort

1. **Per-request fixes for the biggest gold losses** (2026-11-18 run): qf23 dir-AP/PA
   (addressed by #53: 86% recall in a replay), qx09 only female (#47, #58), qp07 isolated
   words (3%), qf13 natural images (10%), qf07 (5%), qf12 (0). One request at a time, not
   new query families.
2. **Plan fields for what has no field yet:** stimulus content, same-session pairing,
   file presence, phenotype measures, "datasets like dataset X".
3. **Keep alternatives; no datatype+suffix OR:** a rare own phrase drops the validated
   alternatives too (qf03); `(datatype='anatomical_mri' OR suffix='mp2rage')` means "any
   anatomical scan" and is empty when negated (qf27); "CT" resolves to PET through the
   PET-CT synonyms (qf40).
4. **Concept alternatives instead of synonyms:** the synonym measurement
   (2026-11-22) found that misses come from narrower instances (oddball/P300 for ERP, fear
   conditioning, Gabor), not synonyms. Word-level widening gave +0 recall; whole-search
   alternatives with instances are the lever.
5. **Uncertain-tier evidence:** keep the `:AB` scope when a diagnosis or task is promoted
   from README or paper text (second tier was wrong for 9 of 16 Alzheimer's, 5 of 5 ADHD).
6. **Measurement protocol:** 3 uncached runs per variant, per-request means, a paired
   sign-flip test, a lockbox of new requests from `query_log`. Belongs into section 5.
7. **Few-shot pool lint:** examples that break the SQL prompt's own rules (24 diagnoses
   without a text fallback, 13 healthy filters, 11 HAVING counts).
8. **Hard/soft rule in the plan:** a preference field that never becomes WHERE.
9. **relevance_score:** one count per term, not a sum over all matched codes.
10. **Concept-to-task lists:** language without gambling/delay-discounting/food-choice;
    BCI with oddball and P300; emotion recognition is not emotion induction.
11. **Vocabulary lookup:** retrieve top k, then choose with a "none" option, instead of the
    WRatio partial match ("task-based" → a release-from-suppression task, qf29).
12. **Compiler coverage:** numeric acquisition parameters (sidecar values) next.
13. **Later:** vote over several plan samples, per-criterion LLM check of soft criteria,
    fitted ordering score, re-ranker on.

### Code quality, from the evidence-package review

- The "stemmed vector @@ query AND exact vector @@ guard" SQL is written twice by hand
  (`ProbablePaperOnlyEvidence.sql`, `WeakenedSearch.sql`), unescaped: one helper in
  `fulltext/`.
- `DEFAULT_SCORES` could be a property of `Strength`.
- `ConfirmedByDefaultEvidence` is two kinds in one class.
- `TEXTS` means two different things in two classes.

### PR #14: what it would still delete (Paul decides)

- the May benchmarks `benchmarks/eval_rag.py`, `eval_pipeline.py`, `run_query_eval.py`,
  `benchmarks/ground_truth/`, `benchmarks/results/`;
- `ingest/openneuro-crawler/crawl_job.sh`, `fetch_accessions.py`, `ingest/scan_crawl_errors.py`;
- `backend/vocabulary/tools/auto_map_unmapped.py`, `patch_metadata_index.py`.

### Known errors, not changed

- Vocabulary: "type 2 diabetes" → type 1, "pain" → fibromyalgia, "palsy" → Parkinson's
  (strict xfails in #80). Open question: "chronic pain" resolves to fibromyalgia only.
- "at least 60 female participants" is sometimes a count of women, sometimes the subject count.
- Postgres runs with default memory settings.
- 278 public OpenNeuro datasets are missing from the catalogue.
- The gold labels were judged by LLMs; no person has read them.
- `stem_collisions.yaml`, entry `hand`: `handeness` is misspelt (no effect: Postgres
  stems "handedness" to `handed`). The `about` text in `word_form_pairs.json` names the
  old paths `RAG/word_forms.py` and `word_forms.yaml`.

## 8. How to measure and test a change

- **Free replay** (no model calls; compiler, rewriter, text search and tier changes):
  `benchmarks/demand/replay_run.py --recording <recording.json>`. Recordings come from
  `benchmarks/demand/record_run.py` and are kept privately (section 10). Score and log the
  result with `python -m pytest benchmarks/demand --bench --demand-run <result.json> --record`:
  it compares each request with the last logged run and fails when one finds fewer right
  datasets (`benchmarks/demand/gold/README.md`).
- **Gold run** (about 140 model calls): `benchmarks/recall/eval_recall.py run`, then
  `score … --truth benchmarks/demand/gold/requests_truth.json --held-out-file <empty file>`.
  It runs on the server against the live database, with the candidate code mounted.
- **Ordering gold:** `eval_recall.py run --queries benchmarks/demand/gold/ordering/requests.yaml
  --split all`, then `benchmarks/demand/gold/ordering/score_ordering.py <run.json>`.
- **Word forms:** `benchmarks/word_forms/questions/run.py --evidence
  benchmarks/word_forms/questions/evidence.json` (offline; `--model` needs a provider).
- **Chip snapshot**: `UPDATE_CHIP_SNAPSHOT=1 python -m pytest
  tests/services/results/test_chip_snapshot.py`. It reads every `benchmarks/**/*.json`,
  so write it **only in a clean checkout or worktree**: in a working copy with private,
  untracked benchmark files their SQL would end up in the committed snapshot.
- **Tests:** CI runs ruff, mypy, the backend suite, the frontend checks, gitleaks and
  Semgrep. Locally, install as CI does, into a Python 3.12 environment:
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
  Expect about 2,500 passed, 3 skipped, 3 xfailed. Run the suite twice before pushing:
  a few async tests depend on order.
- **In a git worktree:** the editable installs point at the main checkout, so put the
  worktree first: `PYTHONPATH=<wt>/backend:<wt>/backend/vocabulary:<wt>/backend/llm`.
  The BIDS-SQL submodule is empty in a worktree; for mypy set
  `MYPYPATH=<main checkout>/BIDS-SQL` and add it to `PYTHONPATH`.
- **Benchmark tracking tests** (#83): `python -m pytest benchmarks/tracking`; the
  database test needs `BIDSEYE_TEST_PG_DSN`.

## 9. Working rules Paul has set

- **Labels first:** an uploader label on OpenNeuro decides; README text is only the fallback.
- **Every venue of matching:** each criterion matches through every venue that fits
  (recorded fields and ranges, metadata, text, semantic), and the card says which one matched.
- **Backend twins:** every frontend guard gets a matching backend check.
- **Vocabulary not in code:** word lists and code tables come from `value_mappings.yaml`,
  one place per decision. Short forms ("parkinson") are synonyms there, never shortening
  rules in code; abbreviations are matched through curated listings, not interpreted by
  the model. Code names come from the vocabulary's `short_label`/`label`.
- **Explicit defaults:** a natural assumption (species = human) becomes a named default a
  label overrides, and only where the NULLs are measured to be uniform.
- **No SQL in chips:** chips never show SQL; unknown conditions are named in words.
- **One SQL reader; data access by source:** see section 2, points 5 and 6.
- **Code structure:** `backend/main.py` stays thin (startup pieces in their own modules,
  called in one line); related constants go into one enum; own exception types, callers
  catch only those, and a savepoint for database failures on shared sessions; evidence
  classes are named `<Strength><how it matched>Evidence`.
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

Everything that is code is on GitHub (`main` plus the open PR branches). Clone it, then:

```bash
gh repo clone BIDS-Eye && cd BIDS-Eye
git submodule update --init && git config core.hooksPath .githooks
git config user.email <your GitHub noreply address>
```

The repository's `.githooks/pre-commit` checks staged lines. The sending machine also had
a **pre-push** hook that refuses commits with a non-noreply author email; it is in the
archive (`hooks/`). Install both by pointing `core.hooksPath` at a folder holding the two.

**Only on the sending machine, packed in a private archive**
(`~/bids-eye-handoff-2026-11-30.tgz`; its `README.txt` says how to unpack). It contains
server details, private benchmark results and old history that still holds the text the
rewrites removed, so keep it private and never push from it:

| What | In the archive |
|---|---|
| Claude memory notes of all sessions (server access and deploy history, Paul's rules, what each session left open) | `claude-memory/` |
| Private and ignored files of the main checkout: benchmark results (demand, recall, easy, OpenNeuro facets), research notes, reports, a reference book | `untracked/` |
| Every local branch of the sending machine, including old-history branches and the snapshots `wip/main-2026-11-27-*` (they hold private reports) | `local-branches.bundle` |
| The commit map of the 2026-11-14 rewrite | `history-maps/` |

Not in the archive: the SSH key and SSH config entry for the server, the local `.env`
files, and the commit map of the 2026-11-28 rewrite (it was made on another machine).
Copy those by hand. The repository's hooks are tracked (`.githooks/`, pre-commit and
pre-push).

**Do not push the old local branches.** After the 2026-11-28 rewrite, which replaced home
paths and the owner login in every commit, the sending machine's branches still held the
old text. Every commit on them has a rewritten twin on GitHub (checked by message); what
had none is in section 4 ("Pushed for the move").

**For Claude on the new machine:** put the memory notes where Claude Code keeps a
project's memory (`~/.claude/projects/<repository path with / replaced by ->/memory/`).
`MEMORY.md` is the index. Notes name worktree paths of the sending machine; the branches
they name are on GitHub unless this file says otherwise. Hashes in notes written before
2026-11-28 evening are old ones.
