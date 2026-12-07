"""What more than one search stage uses (STAGES.md); the stages themselves are
in search_pipeline/ and llm/preprocess/.

  schema/          the catalogue's tables and fields, and their checks
  sources/         the SQL that reads each source of a field
  fulltext/        full-text search inside the SQL and word form counts
  database_stats/  what the database contains, kept in memory: column
                   coverage, known values, institution and place names
  uncertain/       the tier of datasets a filter cannot check (ages, diagnosis,
                   sex, scanner or text that a dataset does not record)
  evidence/        why a dataset matched, for ranking and the cards
  stores/          records of translated questions and searches (durable and
                   in memory)
  indexing/        offline LLM jobs over datasets (ingest/backfill/ and the
                   crawler, not requests)
  asked.py         what the conditions of a generated query ask for
  query_guard.py   guards that keep one generated query from taking the server down
  sql_tree.py      reading the sqlglot tree of a generated query
  switches.py      the environment variables that turn a search feature on or off

A module is named for what it holds, a noun phrase with the main noun last
(word_form_counts, saved_sql, open_searches). The package already
says the role, so no _store, _service, _manager or _utils suffix.
"""
