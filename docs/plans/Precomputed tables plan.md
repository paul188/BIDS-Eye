# Plan: precomputed tables (remove the flags, participant aggregates)

Status on 2026-12-02: planned, nothing done yet. Code is
`backend/services/database_stats/database_stats.py` (`PrecomputedTables`);
the tables are filled by `ingest/openneuro-crawler/remote/dataset_facets.py`
(post_crawl.py's "summaries" step).

## Background: production check, 2026-12-02 (read-only)

Both precomputed things are per-dataset summaries of `bids_objects`, the file
table (2.7M rows), kept at dataset level: `bids_dataset_facets` (distinct
datatype, suffix, task per dataset, ~21k rows) and `bids_datasets.n_subjects`.
Nothing comes from `bids_participants`.

| Check | Result |
|---|---|
| Datasets / with files | 1,726 / 1,724 |
| With files, no facet rows | 0 |
| With files, `n_subjects` NULL | 0 |
| Facet rows missing or extra compared to the files | 0 / 0 |
| `n_subjects` different from a fresh count | 0 |

The full comparison took 0.4 s + 0.25 s (index
`ix_bids_objects_dataset_filetype`), so it is cheap enough to run at startup.

`PrecomputedTables` only decides whether the search may use the summaries,
re-read every 10 minutes. Since they are always complete, the flags only
matter after a failure. They are replaced by one check at startup that
says so loudly.

## 1. Remove `PrecomputedTables`; the search always uses the summaries

- [ ] `database_stats.py`: delete `PrecomputedTables`, `DatabaseStats.precomputed`
      and its line in `load()`, and its entry in the module docstring.
- [ ] `ValueCounts.read`: drop the `facets=` argument; always count the facet
      fields from `bids_dataset_facets`.
- [ ] `sql_rewriter._use_precomputed`: drop the two flag reads and the
      `not (facets or counts)` early return. Keep the sqlglot fallback
      (unparsable SQL runs unchanged).
- [ ] `file_metadata.py` (~line 136): drop the flag; use the facets table
      whenever the columns are all facet fields.
- [ ] `uncertain/classify.py`: drop `ProbablePatientsNotCountedEvidence.stored_subject_counts`;
      always read `n_subjects`.
- [ ] Tests: delete the `PrecomputedTables` monkeypatches (conftest.py,
      test_patient_count.py, test_scanner_sex_venues*.py); fold
      test_precomputed_tables.py into tests of the rewrite. Expected SQL in
      tests that assumed "flags off" changes; the postgres tests must
      fill `bids_dataset_facets` / `n_subjects` in their fixtures (call
      `dataset_facets.refresh` or insert rows).
- [ ] Comments in `schema/tables.py` at `dataset_facets` and `n_subjects`:
      "per-dataset summary of bids_objects, filled by post_crawl.py
      (remote/dataset_facets.py); the search reads it instead of the files",
      with the slow question each answers ("Which datasets have BOLD fMRI
      files?", "How many subjects does this dataset have?").

## 2. Startup check instead of the flags

- [ ] At backend startup (where `database_stats.load()` first runs), run the
      full comparison once: facet rows missing/extra, `n_subjects` that differ
      from a fresh count (same SQL as `dataset_facets.check()`; maybe share it).
      It is under a second today.
- [ ] Anything wrong → `log.error` naming the number of datasets, a few
      accession ids, and the fix:
      `python -m remote.dataset_facets --refresh-all`. The search keeps
      running (results for those datasets may be incomplete).
- [ ] A failure of the check itself (`SQLAlchemyError`, tables missing) is
      logged and does not stop startup.
- [ ] Test: fake connection returns differences → error logged; none → silent.

Accepted gap: during a crawl, newly indexed datasets are missed by datatype
and subject-count searches until post_crawl.py finishes (minutes; crawls are
rare). A failed summaries step already logs "[post-crawl] Dataset summaries
failed".

1 and 2 in one PR. Check before deploy: production still all 0 (query above).

## 3. Measure before precomputing participant aggregates

Possible aggregates of `bids_participants` per dataset: number of rows, count
per diagnosis, per sex, recorded age range, or a "participant facets" table
`(dataset, diagnosis, sex, handedness, count)` that keeps combinations together
(separate counts can't answer "10 female PD patients"). Each is a copy that
post_crawl.py must keep current, so only worth it if participant queries are
slow.

`query_log` stores no timings, so measure by re-running:

- [ ] Read-only queries on production: allowed by Paul (2026-12-02).
- [ ] Row counts: `bids_participants` total, per dataset (max, median).
- [ ] From `query_log.payload`, pick ~20 recent searches whose SQL reads
      `bids_participants` (diagnosis, sex, age, min_subjects).
- [ ] Re-run their executed SQL with `EXPLAIN (ANALYZE, BUFFERS)` in a
      read-only transaction; note time and whether the participant part
      dominates.
- [ ] Write the numbers here. Decide: nothing (fast enough), an index, or
      which aggregate. If an aggregate: own plan, refreshed in
      `dataset_facets.py` and covered by the startup check from 2.
